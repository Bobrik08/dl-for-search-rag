"""Use the same cached retrieval results as the search screen."""
import streamlit as st
from context import evidence, merge, select, TOP, recursive_split
from dataset import OUT, load
from generate_answer import answer, paraphrase


def display_metrics(queries):
    results = load(OUT / "context.json")
    if (OUT / "lsh.json").exists():
        stats = load(OUT / "lsh.json")
        with st.expander("Качество LSH относительно точного векторного поиска"):
            import numpy as np
            st.table([{"Радиус":r,
                       "Recall@10":float(np.mean([x["recall"] for x in stats["rows"] if x["radius"]==r])),
                       "Проверено векторов":float(np.mean([x["scanned"] for x in stats["rows"] if x["radius"]==r]))}
                      for r in (0,1)])
    st.subheader("Проверка контекста")
    st.caption("20 запросов · 38 опорных фактов, выделенных ИИ · 5 источников на вопрос")
    st.table([{"Режим":label,
               "Context precision":round(results[key]["precision"],4),
               "Proxy recall":f"{results[key]['recall']:.1%}",
               "Без оценки ANTIQUE":results[key]["unjudged"]}
              for key,label in [("Final","Один запрос"),("Fusion","RAG-Fusion")]])
    st.caption("Precision — средняя AP по уникальным ответам с учётом всех релевантных документов "
               "в исходной разметке ANTIQUE. Recall — доля фактов с косинусом ≥ 0,60 хотя бы к одному "
               "фрагменту. Совпадение по смыслу не подтверждает истинность ответа.")
    with st.expander("Как размер фрагмента влияет на покрытие"):
        st.table([{"Слов":int(k.split("/")[0]), "Перекрытие":int(k.split("/")[1]),
                   "Фактов в исходном документе":f"{round(v * results['facts'])} / {results['facts']}"}
                  for k,v in results["coverage"].items()])
        st.caption("Здесь рассматриваются все фрагменты эталонного документа каждого факта. "
                   "В поиске используем 64 слова и перекрытие 12.")
    key = st.selectbox("Разобрать пример", list(queries), format_func=queries.get, key="case")
    item = results["questions"][key]
    ref = evidence()[key]
    st.text("Переформулировка · " + ref["rewrite"])
    st.table([{"Опорный факт":fact, "ID":d,
               "Один запрос":"✓" if item["Final"]["matched"][j] else "—",
               "RAG-Fusion":"✓" if item["Fusion"]["matched"][j] else "—"}
              for j,(d,fact) in enumerate(ref["facts"])])
    if st.button("Открыть этот вопрос в RAG"):
        st.session_state["current"] = queries[key]
        st.session_state["question_next"] = queries[key]
        st.rerun()


def generate_safely(func, *args):
    try:
        return func(*args)
    except ImportError as exc:
        st.error(f"Для Qwen нужен Mac с Apple Silicon и окружение MLX. Проверьте запуск через Запустить.command. {exc}")
    except Exception as exc:
        st.error(f"Модель не ответила. Проверьте загрузку весов и свободную память. {exc}")
    return None


def rag_page(queries, index, lookup):
    st.title("Ответ с источниками")
    st.caption("Final / LSH → рекурсивные фрагменты → Qwen3 4B Instruct · локально на Apple Silicon")
    state = st.session_state
    if "question_next" in state:
        state.pop("rag_run", None)
        state["custom_rewrite"] = ""
        state["rag_question"] = state.pop("question_next")
    if "rag_question" not in state:
        state["rag_question"] = state.get("current", queries["714612"])
    with st.form("rag_request"):
        text = st.text_input("Вопрос на английском", key="rag_question", max_chars=500).strip()
        use_rewrite = st.checkbox("Объединить выдачи двух формулировок через RAG-Fusion", value=True)
        custom = st.text_input("Вторая формулировка (необязательно)", max_chars=500,
                               key="custom_rewrite", placeholder="Для тестовых вопросов есть готовый вариант, для остальных поможет Qwen").strip()
        retrieval = st.selectbox("Поиск по корпусу", ["Final", "LSH + векторная база"])
        go = st.form_submit_button("Собрать контекст", type="primary")
    if go and not text:
        st.warning("Введите вопрос.")
    if go and text:
        state.pop("rag_run", None)
        rewritten = ""
        if use_rewrite:
            records = evidence()
            fixed = {t:records[key]["rewrite"] for key,t in queries.items()}
            rewritten = custom or fixed.get(text, "")
            if not rewritten:
                with st.spinner("Qwen уточняет запрос. При первом запуске скачиваются веса…"):
                    rewritten = generate_safely(paraphrase, text)
        if rewritten is not None:
            with st.spinner("Выбираю источники и фрагменты…"):
                engine = index()
                if retrieval == "Final":
                    rows, vec = lookup(text)
                    first = rows["Final"]
                    second = lookup(rewritten)[0]["Final"] if rewritten else []
                else:
                    vec = engine.bi([text])[0]
                    first, scanned = engine.lsh.search(vec, 10)
                    second = engine.lsh.search(engine.bi([rewritten])[0], 10)[0] if rewritten else []
                    st.caption(f"LSH проверил {scanned} из {len(engine.ids)} векторов.")
                ids = merge(first, second)[:TOP]
                parts = select(engine.docs, ids, vec, engine.bi, splitter=recursive_split)
                state["current"] = text
                state["rag_run"] = dict(question=text, rewrite=rewritten, parts=parts,
                                        original=first, second=second, method=retrieval)
    run = state.get("rag_run")
    if run and run["question"] == text:
        st.subheader(run["question"])
        if run["rewrite"]:
            st.text("Вторая формулировка · " + run["rewrite"])
        if st.button("Сгенерировать ответ Qwen", type="primary"):
            with st.spinner("Qwen читает выбранные фрагменты. Первый запуск требует загрузки весов…"):
                run["result"] = generate_safely(answer, text, run["parts"])
        if run.get("result"):
            result = run["result"]
            with st.container(border=True):
                st.text(result["answer"])
                if result["source"]:
                    n = result["source"]
                    st.caption(f"Цитата из источника [{n}] · {run['parts'][n-1]['doc']}")
                    st.text(result["quote"])
                    st.caption("Проверено совпадение цитаты с текстом. Сверьте смысл ответа с источником.")
        st.subheader("Контекст, который получает модель")
        for i,p in enumerate(run["parts"], 1):
            d = p["doc"]
            ranks = [str(row.index(d)+1) if d in row else "—" for row in (run["original"], run["second"])]
            with st.expander(f"[{i}]  {d}  ·  косинус {p['cosine']:.3f}", expanded=i==1):
                st.text(p["text"])
                st.caption("Позиция в " + run.get("method","Final") + " · " + " / ".join(ranks if run["rewrite"] else ranks[:1]))
                if d in index().docs and st.checkbox("Показать полный документ", key="full_"+d):
                    st.text(index().docs[d])
    st.divider()
    display_metrics(queries)
