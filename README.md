# Flight Delay Risk Checker (CIS 412, Team Uncs)

Streamlit app that scores a scheduled DC-to-New York flight for risk of arriving 15+ minutes late,
using only information known before departure (carrier, origin, destination, scheduled departure
time, day of week).

Files
- app.py: the Streamlit app
- model.joblib: final model and decision threshold saved by the Phase 2 notebook (Section 4.4)
- requirements.txt: Python packages
- FlightDelays.csv: dataset (optional)
- Notebook: link to the shared Colab for Phase 2

Run locally: pip install -r requirements.txt, then: streamlit run app.py
