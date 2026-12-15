"""Local UI for the ANTIQUE search service."""
import streamlit as st

from dataset import DATA, OUT, corpus, load, save
from engine import Search
from project import evaluate, validate
from review import make_form
from rag_ui import rag_page

st.set_page_config(page_title="ANTIQUE · Поиск ответов", page_icon="🔎", layout="wide")
st.markdown("""
<style>
.block-container {max-width:1120px;padding-top:3rem;padding-bottom:5rem}
h1,h2,h3 {letter-spacing:-.03em}
.brand {font-size:13px;font-weight:700;letter-spacing:.13em;color:#007367}
.st-key-find button {width:100%}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def data():
    return corpus()


@st.cache_resource(show_spinner="Готовлю MiniLM и векторный индекс. Первый запуск займёт несколько минут…")
def index():
    return Search(data()[0])


@st.cache_data(show_spinner=False, max_entries=30)
def lookup(text):
    engine = index()
    return engine.query(text)


def preview(text):
    st.text(text[:470] + ("…" if len(text) > 470 else ""))
    if len(text) > 470:
        with st.expander("Весь ответ"):
            st.text(text)


def send_to_rag():
    st.session_state["section"] = "RAG"
    st.session_state["question_next"] = st.session_state.current


def search_page():
    st.title("Поиск по ответам")
    st.caption("6 486 ответов Yahoo! Answers  ·  Английский язык  ·  Локальный поиск")
    with st.form("ask"):
        left, right = st.columns([5, 1], vertical_alignment="bottom")
        q = left.text_input("Ваш вопрос", value=st.session_state.get("example", ""),
                            placeholder="How do you prevent chicken from drying out?", max_chars=500)
        submit = right.form_submit_button("Найти", type="primary", width="stretch")
    if submit:
        st.session_state["current"] = q.strip()
    if not st.session_state.get("current"):
        st.subheader("Попробуйте один из запросов")
        for key in ("3078448", "714612", "3206998", "4473331"):
            if st.button(queries[key], key="ex"+key, width="stretch"):
                st.session_state.update(current=queries[key], example=queries[key])
                st.rerun()
        return
    text = st.session_state.current
    with st.spinner("Сравниваю выдачи…"):
        rows, vector = lookup(text)
    method = st.radio("Этап поиска", [*rows, "IVF"], index=4, horizontal=True)
    if method == "IVF":
        probes = st.select_slider("Число списков IVF", [1, 2, 4, 8, 16, 32, 64], value=8)
        service = index()
        found, scanned = service.ivf.scan(vector, probes, 10)
        rows["IVF"] = [service.ids[i] for i in found]
        common = len(set(rows["IVF"]) & set(rows["Dense"]))
        st.caption(f"Просмотрено {scanned} ответов и 64 центра. Совпало с Dense {common} из 10.")
    st.caption({"BM25": "Совпадения по словам", "Dense": "Точный поиск по векторам",
                "RRF": "Объединение BM25 и Dense по позициям",
                "BM25+CE": "Переранжирование 30 кандидатов BM25",
                "Final": "Переранжирование 30 кандидатов RRF",
                "IVF": "Приближённый поиск по векторам"}[method])
    st.subheader(text)
    st.button("Передать вопрос и выдачу Final в RAG", on_click=send_to_rag)
    for rank, doc in enumerate(rows[method], 1):
        with st.container(border=True):
            places = [f"{m} · {r.index(doc)+1}" for m, r in rows.items() if m != method and doc in r]
            st.markdown(f"**{rank:02}** &nbsp; `{doc}`")
            preview(docs[doc])
            if places:
                st.caption("В других десятках    /    " + "    /    ".join(places))


def compare():
    st.title("Сравнение методов")
    scores = load(OUT / "scores.json")
    if scores["mode"] == "team":
        st.success("По оценкам команды")
    elif scores["mode"] == "ai":
        st.info("20 вопросов · 380 пар · независимые оценки ИИ 0–2")
    else:
        st.info("Предварительно. 347 оценок ANTIQUE и 33 оценки ИИ. Свою разметку можно загрузить на вкладке «Разметка».")
    topic = st.selectbox("Выборка", ["Все 20 вопросов", *queries],
                         format_func=lambda k: queries.get(k, k))
    means = scores["means"] if topic not in queries else scores["per_query"][topic]
    st.table([{"Метод": name, "nDCG@10": round(v[0],4), "MAP@10" if topic not in queries else "AP@10": round(v[1],4),
               "MRR@10" if topic not in queries else "RR@10": round(v[2],4),
               "Δ nDCG к BM25": round(v[0]-means["BM25"][0],4)} for name,v in means.items()])
    if topic in queries:
        runs = load(OUT / "runs.json")[topic]
        grades = load(OUT / "judgments.json")[topic]
        st.caption("В каждой колонке — позиция документа. Прочерк означает, что он не вошёл в десятку.")
        st.table([{"ID": doc, "Оценка": grades[doc], **{name:str(ids.index(doc)+1) if doc in ids else "—"
                  for name,ids in runs.items()}} for doc in dict.fromkeys(d for row in runs.values() for d in row)])
        selected = st.selectbox("Открыть текст по ID", list(grades))
        st.text(docs[selected])
        return
    st.caption(f"Final против BM25 · парный тест по nDCG@10 · p = {scores['p']:.5f} · "
               f"улучшений {scores['wins']}, ухудшений {scores['losses']}")
    st.subheader("IVF и точный поиск")
    ivf = load(OUT / "ivf.json")
    st.table([{"nprobe":r["probes"], "Recall@10":round(r["recall"],3),
               "Ответов в среднем":round(r["scanned"],2), "Доля вычислений":f"{100*r['work']/ivf['count']:.1f}%"}
              for r in ivf["rows"]])
    st.caption(f"Векторы занимают {ivf['vector_bytes']} байт, центры и ID добавляют {ivf['extra_bytes']} байт. "
               "Считаем скалярные произведения с учётом 64 центров. Recall сравнивает соседей с точным Dense.")
    with st.expander("Пять примеров ошибок предварительного прогона"):
        for key, desc in [
            ("3155314","Ответ про ужин с бараниной вместо объяснения названия отруба."),
            ("4473331","Опечатка в слове rabbit. Общий совет про поводок вытеснил ответ про кролика."),
            ("3206998","Ответ про снежного ангела вместо производства искусственного снега."),
            ("4462511","Ответ предлагает дальнейшие действия, хотя спрашивают о признаках."),
            ("443848","Рекомендация книги уступила совету об отдельном трюке.")]:
            st.text(queries[key])
            st.caption(desc)


def judge():
    st.title("Разметка")
    st.write("Объединены первые десятки пяти методов. Оцените каждую пару независимо, без подсказок о ранге.")
    st.markdown("**0** — нет полезного ответа или явная ошибка. **1** — частичный ответ. "
                "**2** — убедительный ответ с учётом условий вопроса.")
    pool = load(OUT / "pool.json")
    form = make_form(docs, queries, pool)
    st.download_button("Скачать форму для 380 пар", form.read_bytes(), "review.html", "text/html")
    st.write("Откройте скачанный HTML в браузере, оцените все пары и сохраните JSON. Загрузите его сюда для пересчёта.")
    file = st.file_uploader("Оценки команды", type="json")
    if file is None:
        return
    import json
    try:
        labels = json.loads(file.getvalue())
        validate(pool, labels)
    except (ValueError, AttributeError, TypeError):
        st.error("Проверьте файл. Нужны все 380 пар с целочисленными оценками 0, 1 или 2.")
        return
    if st.button("Сохранить оценки и пересчитать метрики", type="primary"):
        save(DATA / "human.json", {q:{d:labels[q][d] for d in ids} for q,ids in pool.items()})
        evaluate(docs, queries, official, load(OUT/"runs.json"), load(OUT/"ivf.json"))
        st.success(f"Проверено {sum(map(len, pool.values()))} пар. Откройте «Сравнение».")


st.markdown('<div class="brand">ANTIQUE &nbsp; / &nbsp; ПОИСК И РАНЖИРОВАНИЕ</div>', unsafe_allow_html=True)
page = st.radio("Раздел", ["Поиск", "RAG", "Сравнение", "Разметка"], horizontal=True, key="section", label_visibility="collapsed")
docs, queries, official = data()
{"RAG": lambda: rag_page(queries, index, lookup), "Поиск": search_page, "Сравнение": compare, "Разметка": judge}[page]()
