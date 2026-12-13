"""Локальное демо и слепая разметка документов."""
import json

import streamlit as st

from food_image import cited_recipe, generate_food_image
from rag import answer
from run import evaluate, labels, save
from search import BM25, DATA, OUTPUT, Search, corpus, queries


@st.cache_resource
def index():
    return Search(recipes, BM25(recipes))


st.set_page_config(page_title="По рецепту — DL for Search", page_icon="🥣")
st.caption("DL FOR SEARCH   /   10 000 РЕЦЕПТОВ")
page = st.segmented_control("Режим", ["Поиск", "Эксперименты", "Разметка"],
                            default="Поиск", label_visibility="collapsed")
tasks = queries()
recipes = st.cache_resource(corpus)()
state = st.session_state

if page == "Разметка":
    st.title("Оценка рецептов")
    pool = json.loads((OUTPUT / "pool.json").read_text())
    cp2 = st.checkbox("Только 200 пар BM25 для CP2", value=True)
    if cp2:
        runs = json.loads((OUTPUT / "runs.json").read_text())
        bm25 = {q: set(row["BM25"]) for q, row in runs.items()}
        pool = {q: [i for i in ids if i in bm25[q]] for q, ids in pool.items()}
    path = DATA / "human.json"
    grades = labels(path)
    pending = [(k, i) for k, ids in pool.items() for i in ids if i not in grades.get(k, {})]
    total = sum(map(len, pool.values()))
    st.progress(1 - len(pending) / total, f"Проверено {total - len(pending)} из {total}")
    st.caption("2 — прямой ответ с нужными условиями. 1 — близкий вариант, детали не хватает. "
               "0 — совпадают только отдельные слова или тема другая.")
    if not pending and cp2:
        st.success("Оценки для CP2 собраны. Команда для подсчёта — .venv/bin/python run.py baseline")
    elif not pending:
        st.success("Все пары проверены. Пересчитайте метрики на оценках команды.")
        if st.button("Пересчитать результаты"):
            evaluate()
            st.success("Готово. Откройте «Эксперименты».")
    choices = ["Первая без оценки", "Моя часть · 01–10", "Саша · 11–20", "Изменить оценку"]
    part = st.selectbox("Очередь", choices)
    if part == choices[3]:
        k = st.selectbox("Вопрос", list(pool))
        i = st.selectbox("Номер рецепта", pool[k])
        st.caption(f"Сохранённая оценка — {grades.get(k, {}).get(i, 'нет')}")
    else:
        if part != choices[0]:
            pending = [(k, i) for k, i in pending if (int(k[1:]) <= 10) == (part == choices[1])]
        if not pending:
            st.info("В этой очереди всё проверено.")
            st.stop()
        k, i = pending[0]
    st.subheader(next(q["question"] for q in tasks if q["id"] == k))
    st.write(f"**{recipes[i]['name']}** · № {i}")
    st.caption(recipes[i]["ingredients"])
    st.text(recipes[i]["text"])
    for grade, col in enumerate(st.columns(3)):
        if col.button(["0 · Мимо", "1 · Частично", "2 · Отвечает"][grade],
                      key=f"{k}_{i}_{grade}", width="stretch"):
            grades = labels(path)
            grades.setdefault(k, {})[i] = grade
            save(path, grades)
            st.rerun()

elif page == "Эксперименты":
    st.title("Что улучшает поиск")
    stats = json.loads((OUTPUT / "results.json").read_text())
    kind = "Оценки команды" if stats["manual"] else "Черновые оценки ИИ"
    st.caption(f"{kind} · {len(tasks)} вопросов · {stats['pairs']} пар")
    a, b, c = st.columns(3)
    a.metric("Δ nDCG@10 к BM25", f"{stats['delta']:+.3f}")
    b.metric("Context precision", f"{stats['precision']:.3f}")
    c.metric("Proxy recall", f"{stats['recall']:.0%}")
    headers = ["nDCG@10", "MAP@10", "MRR@10"]
    rows = [{"Метод": m, **dict(zip(headers, (f"{v:.4f}" for v in values)))}
            for m, values in stats["means"].items()]
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption(f"Парный перестановочный тест для Final и BM25 по nDCG@10 · p = {stats['p']:.4f}")
    st.subheader("Сравнить выдачи")
    k = st.selectbox("Запрос", [q["id"] for q in tasks],
                     format_func=lambda k: next(q["question"] for q in tasks if q["id"] == k))
    runs = json.loads((OUTPUT / "runs.json").read_text())[k]
    for col, default in zip(st.columns(2), [0, 3]):
        method = col.selectbox("Метод", list(runs), index=default, key=f"method_{default}")
        col.caption(f"nDCG@10 · {stats['ndcg'][method][k]:.3f}")
        for pos, i in enumerate(runs[method], 1):
            col.write(f"**{pos}**  {recipes[i]['name']} · № {i}")

else:
    st.title("По рецепту")
    st.write("Спросите про ингредиенты, температуру или отдельный шаг.")
    with st.form("search"):
        question = st.text_input("Ваш вопрос", placeholder=tasks[9]["question"], max_chars=500)
        web = st.checkbox("Разрешить агенту отправлять запросы в интернет")
        follow = st.checkbox("Уточнить предыдущий вопрос", disabled="result" not in state)
        submit = st.form_submit_button("Найти ответ", type="primary")
    if submit:
        previous = state.result["question"] if follow and "result" in state else ""
        with st.spinner("Ищу источники и формулирую ответ…"):
            state.result = answer(index(), question.strip() or tasks[9]["question"], web, previous)
        state.pop("dish_image", None)
        st.rerun()
    if "result" not in state:
        st.caption("Нажмите «Найти ответ» с пустым полем для примера про клубничное какао.")
        st.stop()
    result = state.result
    st.caption(f"{result['tool']}   ·   {result['query']}")
    with st.container(border=True):
        st.subheader("Ответ")
        st.text(result["answer"])
        for j, (source, passage) in enumerate(result["sources"], 1):
            with st.expander(f"[{j}] {source}"):
                if result["tool"] == "web_search":
                    st.link_button("Открыть источник", source)
                st.text(passage)
        cited = cited_recipe(result)
        if cited is not None and "dish_image" not in state and st.button("Показать, как может выглядеть блюдо"):
            recipe_id, passage = cited
            try:
                with st.spinner("Генерирую иллюстрацию блюда…"):
                    state.dish_image = generate_food_image(recipes[recipe_id], passage, result["answer"])
                st.rerun()
            except RuntimeError as error:
                st.warning(str(error))
        if "dish_image" in state:
            st.image(state.dish_image, caption="Иллюстрация, сгенерированная моделью", width=420)
    if result["runs"]:
        method = st.radio("Первые десять рецептов", ["BM25", "Dense", "RRF", "Final"],
                          horizontal=True, index=3)
        st.caption("Ответ выше всегда строится по первым двум фрагментам Final.")
        for pos, i in enumerate(result["runs"][method], 1):
            recipe = recipes[i]
            with st.expander(f"{pos}  ·  {recipe['name']}  ·  № {i}"):
                st.caption(recipe["ingredients"])
                st.text(recipe["text"])
