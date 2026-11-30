"""Render BRFSS fields from the backend's public schema."""
import streamlit as st


def format_value(name, value, schema):
    if value is None:
        return "Không biết / không áp dụng"
    return schema[name].get("option_labels", {}).get(str(int(value)) if float(value).is_integer() else str(value), str(value))


def patient_inputs(sample, prefix, schema):
    values = {}
    preferred = [schema[name]["group"] for name in ("SEX", "GEN_HLTH", "HIGH_BP", "EDUCATION_LEVEL") if name in schema]
    groups = list(dict.fromkeys(preferred + [spec["group"] for spec in schema.values()]))
    labels = {"Thông tin cơ bản": "Cơ bản", "Sức khỏe và sinh hoạt": "Sức khỏe",
              "Tiền sử và thuốc đang dùng": "Tiền sử", "Hoàn cảnh và chăm sóc sức khỏe": "Bổ sung"}
    tabs = st.tabs([labels.get(group, group) for group in groups])
    for tab, group in zip(tabs, groups):
        with tab:
            fields = {name: spec for name, spec in schema.items() if spec["group"] == group}
            st.caption(f"{group} · {len(fields)} thông tin")
            for name, spec in fields.items():
                widget_key = f"{prefix}_{name}"
                if widget_key not in st.session_state:
                    st.session_state[widget_key] = sample[name]
                if spec["kind"] == "category":
                    values[name] = st.selectbox(spec["display_name"], [None] + spec["values"], key=widget_key,
                        format_func=lambda value, field=name: format_value(field, value, schema))
                else:
                    integer = spec.get("integer", False)
                    values[name] = st.number_input(spec["display_name"], value=None,
                        min_value=int(spec.get("min", 0)) if integer else float(spec.get("min", 0)),
                        max_value=(int(spec["max"]) if integer else float(spec["max"])) if "max" in spec else None,
                        step=1 if integer else 0.1, key=widget_key,
                        help="Để trống nếu không biết hoặc không áp dụng.")
    return values
