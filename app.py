"""Flight Delay Risk Checker - CIS 412 Team Project Phase 2 (Team Uncs).

Loads the final model and decision threshold saved by the notebook (model.joblib),
then scores one flight using only information known before departure.
"""
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Flight Delay Risk Checker", page_icon="✈️")

# The model was trained on these exact categories (same cut points as the notebook).
TIME_BLOCK_BINS = [0, 900, 1200, 1500, 1800, 2400]
TIME_BLOCK_LABELS = ["1 Early (before 9am)", "2 Late morning (9-12)", "3 Midday (12-3pm)",
                     "4 Afternoon (3-6pm)", "5 Evening (6pm+)"]
DAYS = {"Monday": "1", "Tuesday": "2", "Wednesday": "3", "Thursday": "4",
        "Friday": "5", "Saturday": "6", "Sunday": "7"}
CARRIERS = ["CO", "DH", "DL", "MQ", "OH", "RU", "UA", "US"]
ORIGINS = ["BWI", "DCA", "IAD"]
DESTS = ["EWR", "JFK", "LGA"]
BASE_RATE = 0.194  # share of flights in the data that arrived 15+ minutes late


@st.cache_resource
def load_model():
    saved = joblib.load("model.joblib")  # dict: {"model": pipeline, "threshold": float}
    return saved["model"], float(saved["threshold"])


def time_block(hhmm: int) -> str:
    return str(pd.cut([hhmm], bins=TIME_BLOCK_BINS, labels=TIME_BLOCK_LABELS, right=False)[0])


model, threshold = load_model()

st.title("✈️ Flight Delay Risk Checker")
st.caption("DC-area to New York-area flights. Uses only information an airline knows "
           "before the plane leaves. CIS 412, Team Uncs.")

st.subheader("Enter a scheduled flight")
col1, col2 = st.columns(2)
carrier = col1.selectbox("Carrier", CARRIERS)
day_name = col2.selectbox("Day of week", list(DAYS))
origin = col1.selectbox("Origin airport", ORIGINS, index=1)
dest = col2.selectbox("Destination airport", DESTS, index=2)
dep_time = st.time_input("Scheduled departure time", value=pd.Timestamp("17:30").time())

hhmm = dep_time.hour * 100 + dep_time.minute
flight = pd.DataFrame([{
    "CARRIER": carrier,
    "ORIGIN": origin,
    "DEST": dest,
    "DAY_WEEK": DAYS[day_name],
    "DEP_BLOCK": time_block(hhmm),
}])

if st.button("Check delay risk", type="primary"):
    risk = float(model.predict_proba(flight)[0, 1])
    flagged = risk >= threshold

    st.subheader("Result")
    st.metric("Model risk score (0 to 1)", f"{risk:.2f}")
    if flagged:
        st.error(f"HIGH RISK: this flight is flagged (risk {risk:.2f} is at or above the "
                 f"{threshold:.2f} cutoff).")
        st.write("Suggested low-cost actions: extra turnaround buffer, early passenger notice. "
                 "Costly actions (standby crew) should only be used for the highest-risk "
                 "flights, after a person reviews the flag.")
    else:
        st.success(f"Not flagged (risk {risk:.2f} is below the {threshold:.2f} cutoff).")
        st.write("Not flagged does not mean guaranteed on time. The model missed about "
                 "1 in 3 delayed flights in testing.")
    st.caption(f"Time block used by the model: {flight.loc[0, 'DEP_BLOCK']}. "
               f"For comparison, {BASE_RATE:.1%} of all flights in the data were late.")

with st.expander("About this model and its limits"):
    st.markdown(
        """
- **Model:** random forest trained on 2,201 flights from January 2004 (80/20 train/test split).
- **Inputs:** carrier, origin, destination, scheduled departure time block, day of week.
- **Left out on purpose:** actual departure time, the weather flag and day of month (they leak
  information the airline would not have the night before).
- **Test results (441 unseen flights):** caught about 65% of delays, about 32% of flags were
  real delays, ROC-AUC 0.71. That is about 1.6 times better than flagging at random.
- **Limits:** one month, one corridor, 2004 data. It supports decisions and does not make them.
        """
    )
