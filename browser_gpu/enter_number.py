# enter_number_v3.py
from trame.app import get_server
from trame.ui.vuetify3 import VAppLayout
from trame.widgets import vuetify3 as v3, html

# Optional, safe if missing
try:
    import trame_vtk      # type: ignore
    import trame_vuetify  # type: ignore
except Exception:
    pass

server = get_server()
state, ctrl = server.state, server.controller

# One-time defaults
state.setdefault("num", 10)
state.setdefault("result", "—")

def do_compute(**_):
    try:
        n = float(state.num)  # TextField value arrives as string
        state.result = f"{n}² = {n * n}"
    except Exception as e:
        state.result = f"Error: {e}"

ctrl.apply = do_compute

with VAppLayout(server) as layout:
    # Main content area using Vuetify 3 components
    with v3.VMain(style="height: 100vh;"):
        with v3.VContainer(fluid=True, classes="pa-4"):
            html.Div("Enter/Apply (Vuetify 3)", classes="text-h6 mb-4")
            v3.VTextField(
                label="Enter a number",
                type="number",
                v_model=("num", 10),  # <-- bound to state; won't snap back
                clearable=True,
                # Trigger apply on Enter
                on_keyup="(e) => { if (e.key === 'Enter') app.$controller.apply() }",
            )
            v3.VBtn("Apply", classes="ma-2", color="primary", click=ctrl.apply)

            v3.VDivider(classes="my-4")
            html.Div(v_html=("result", "—"), classes="text-subtitle-1")

# Keep empty if you only want Apply/Enter behavior
@state.change("num")
def _on_num_change(**_):
    pass

if __name__ == "__main__":
    server.start()
