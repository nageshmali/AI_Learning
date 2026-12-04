"""
Simple Restaurant Agent using LangGraph

Flow:
    START -> llm -> take_order -> cook -> serve -> END
Every node can retry itself (or go back) up to 2 times.
If retries run out, we tell the user what failed and go to END.

Install:  pip install langgraph langchain-groq python-dotenv
.env file: GROQ_API_KEY=your_key_here
"""


import json
import random
import re
from typing import TypedDict
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import START, END, StateGraph

load_dotenv()

MAX_RETRIES = 2
SUCCESS_RATE = 0.6 #for cook and serve

llm = ChatGroq(model="qwen/qwen3.8-27b", temperature=0)

###############################################################

# STATE

class RestaurantState(TypedDict):
    user_input : str
    dish : str
    quantity : int
    stock : dict
    status : str # "ok","retry","failed"
    message : str
    llm_retries : int
    order_retries : int
    cook_retries : int
    serve_retries : int



# Helper: make "Pani Puri", "pani-puri", "PANIPURI" all become "panipuri"
def normalize(name: str) -> str:
    return re.sub(r"[^a-z]", "", name.lower())

###################################################################

# NODES

# Node 1: LLM extracts dish + quantity from the sentence
# Node 1: LLM extracts dish + quantity from the sentence
def llm_node(state: RestaurantState):
    print(f"\n[LLM] Reading order: '{state['user_input']}'")

    # NOTE: we do NOT give the menu here, otherwise the LLM guesses a menu dish
    prompt = f"""Extract the food order from the text below.
Reply ONLY with JSON like: {{"dish": "panipuri", "quantity": 3}}
Rules:
- dish must be lowercase with no spaces (pani puri -> panipuri).
- Copy the dish name as the user said it. Do NOT guess or change it.
- If the text does not mention any food item, use null for dish.
- If quantity is not mentioned, use 1.
Text: {state['user_input']}"""

    try:
        reply = llm.invoke(prompt).content
        data = json.loads(re.search(r"\{.*\}", reply, re.DOTALL).group())

        # dish is null/empty -> no food found -> treat as failure
        if not data["dish"]:
            raise ValueError("no food item found")

        dish = normalize(str(data["dish"]))
        quantity = int(data["quantity"])
        if not dish or quantity <= 0:
            raise ValueError("empty dish or bad quantity")

        print(f"[LLM] Understood -> dish: {dish}, quantity: {quantity}")
        return {"dish": dish, "quantity": quantity, "status": "ok"}

    except Exception as e:
        retries = state["llm_retries"] + 1
        print(f"[LLM] Failed ({e}). Retry count: {retries}")

        # retries over -> tell the user and exit
        if retries > MAX_RETRIES:
            return {
                "status": "failed",
                "llm_retries": retries,
                "message": "Sorry, I could not understand your order. Please try again later.",
            }

        # otherwise ask the user to type again, then loop back to this node
        print(f"[LLM] I couldn't find a food item. Menu: {list(state['stock'].keys())}")
        new_input = input("Please order from the menu: ")
        return {"user_input": new_input, "status": "retry", "llm_retries": retries}



# Node 2 -> take order
def take_order(state: RestaurantState):
    dish, qty = state["dish"], state["quantity"]
    stock = dict(state["stock"])            # copy so we don't edit the old state
    available = stock.get(dish, 0)

    # Case 2.3: dish exists and there is enough quantity -> confirm
    if available >= qty:
        stock[dish] -= qty
        print(f"[TAKE_ORDER] Confirmed: {qty} x {dish}")
        return {"stock": stock, "status": "ok"}

    # Something is wrong (2.1 or 2.2). Check if we still have retries left.
    if state["order_retries"] >= MAX_RETRIES:
        return {
            "status": "failed",
            "message": f"Sorry, we could not complete your order for '{dish}' (too many tries).",
        }
    retries = state["order_retries"] + 1


    # Case 2.1: dish not on menu (or sold out)
    if available == 0:
        print(f"[TAKE_ORDER] '{dish}' is not available. Menu: {list(stock.keys())}")
        new_input = input("Please order something else from the menu: ")
        # go back to the LLM node with the new input (reset its retries)
        return {"user_input": new_input, "status": "retry",
                "order_retries": retries, "llm_retries": 0}

    # Case 2.2: only partly available
    print(f"[TAKE_ORDER] Only {available} x {dish} available (you asked for {qty}).")
    choice = input("Continue with available quantity? (c) or reorder another dish? (r): ").strip().lower()
    if choice == "c":
        stock[dish] -= available
        print(f"[TAKE_ORDER] Confirmed: {available} x {dish}")
        return {"stock": stock, "quantity": available, "status": "ok"}

    new_input = input("Please type your new order: ")
    return {"user_input": new_input, "status": "retry",
            "order_retries": retries, "llm_retries": 0}


# Node 3: cook (random: 60% pass, 40% fail)
def cook(state: RestaurantState):
    if random.random() < SUCCESS_RATE:
        print(f"[COOK] {state['dish']} cooked successfully!")
        return {"status": "ok"}

    retries = state["cook_retries"] + 1
    print(f"[COOK] Cooking failed. Retry count: {retries}")
    if retries > MAX_RETRIES:
        return {"status": "failed", "cook_retries": retries,
                "message": "Sorry, the kitchen could not cook your order. Not possible right now."}
    return {"status": "retry", "cook_retries": retries}


# Node 4: serve (random: 60% pass, 40% fail)
def serve(state: RestaurantState):
    if random.random() < SUCCESS_RATE:
        print("[SERVE] Order served!")
        return {"status": "ok",
                "message": f"Enjoy your {state['quantity']} x {state['dish']}!"}

    retries = state["serve_retries"] + 1
    print(f"[SERVE] Serving failed. Retry count: {retries}")
    if retries > MAX_RETRIES:
        return {"status": "failed", "serve_retries": retries,
                "message": "Sorry, we could not serve your order. Not possible right now."}
    return {"status": "retry", "serve_retries": retries}



############################################################################
# 3. CONDITIONAL EDGE: one routing function, reads state["status"]
# ---------------------------------------------------------------
def route(state: RestaurantState):
    return state["status"]   # "ok", "retry" or "failed"


##########################################################
# BUILD THE GRAPH

graph = StateGraph(RestaurantState)
graph.add_node("llm",llm_node)
graph.add_node("take_order",take_order)
graph.add_node("cook",cook)
graph.add_node("serve",serve)

graph.add_edge(START, "llm")

# ok -> next node | retry -> loop back | failed -> END
graph.add_conditional_edges(
    "llm",
    route,
    {"ok":"take_order", "retry":"llm", "failed": END}
)

graph.add_conditional_edges(
    "take_order",
    route,
    {"ok":"cook", "retry":"llm", "failed":END}
)

graph.add_conditional_edges(
    "cook",
    route,
    {"ok":"serve", "retry":"cook", "failed":END}
)

graph.add_conditional_edges(
    "serve",
    route,
    {"ok":END, "retry":"serve", "failed":END}
) 

app = graph.compile()


# ---------------------------------------------------------------
# 5. RUN IT
# ---------------------------------------------------------------
if __name__ == "__main__":
    print("Menu: pavbhaji(20), panipuri(10), dosa(10), sandwich(5)")
    user_text = input("What would you like to order? ")

    initial_state = {
        "user_input": user_text,
        "dish": "",
        "quantity": 0,
        "stock": {"pavbhaji": 20, "panipuri": 10, "dosa": 10, "sandwich": 5},
        "status": "",
        "message": "",
        "llm_retries": 0,
        "order_retries": 0,
        "cook_retries": 0,
        "serve_retries": 0,
    }

    result = app.invoke(initial_state)
    print("\n=== FINAL MESSAGE ===")
    print(result["message"])