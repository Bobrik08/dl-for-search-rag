"""Локальный поиск по рецептам."""
import streamlit as st

from food_image import cited_recipe, generate_food_image
from rag import answer
from search import BM25, Search, corpus


@st.cache_resource
def index():
    return Search(recipes, BM25(recipes))


st.set_page_config(page_title="По рецепту — DL for Search", page_icon="🥣")
st.caption("DL FOR SEARCH   /   10 000 РЕЦЕПТОВ")
recipes = st.cache_resource(corpus)()
state = st.session_state

st.title("По рецепту")
st.write("Спросите про ингредиенты, температуру или отдельный шаг.")
with st.form("search"):
    question = st.text_input("Ваш вопрос", max_chars=500).strip()
    web = st.checkbox("Разрешить агенту отправлять запросы в интернет")
    follow = st.checkbox("Уточнить предыдущий вопрос", disabled="result" not in state)
    submit = st.form_submit_button("Найти ответ", type="primary")
if submit and not question:
    st.warning("Введите вопрос.")
elif submit:
    previous = state.result["question"] if follow and "result" in state else ""
    with st.spinner("Ищу источники и формулирую ответ…"):
        state.result = answer(index(), question, web, previous)
    state.pop("dish_image", None)
    st.rerun()
if "result" not in state:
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
