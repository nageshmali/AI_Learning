from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class NumberState(TypedDict):
    number:int

# Define Nodes
def triple_number(state: NumberState):
    return {"number": state["number"] * 3}


def goEven(state: NumberState):
    return {"number": state["number"] + 2}


def goOdd(state: NumberState):
    return {"number": state["number"] * 2}

# Define Conditional Edge
def check_number(state: NumberState):
    if state["number"] % 2 == 0:
        return "even"
    else:
        return "odd"


graph = StateGraph(NumberState)
graph.add_node("triple", triple_number)
graph.add_node("ifEven", goEven)
graph.add_node("ifOdd",goOdd)


graph.add_edge(START, "triple")

graph.add_conditional_edges(
    "triple",
    check_number,
    {
        "even":"ifEven",
        "odd":"ifOdd"
    }
)

graph.add_edge("ifEven", END)
graph.add_edge("ifOdd", END)


app = graph.compile()

initial_state = {"number": 3}

result = app.invoke(initial_state)

print(result)
