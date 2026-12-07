import os

import streamlit.components.v1 as components


_COMPONENT = components.declare_component(
    "learnmate_visitor_token",
    path=os.path.join(os.path.dirname(__file__), "..", "components", "visitor_token"),
)


def browser_visitor_token(issued_token=None):
    return _COMPONENT(
        issued_token=issued_token,
        default="__LEARNMATE_VISITOR_TOKEN_MISSING__",
        key="learnmate-visitor-token",
        height=1,
    )
