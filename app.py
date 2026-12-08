
# Q5(e): Streamlit Interactive Application

import streamlit as st
import pandas as pd
import joblib
import json

from pathlib import Path

BASE = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Hotel Booking Analytics",
    page_icon="🏨",
    layout="wide"
)


@st.cache_resource
def load_model():

    return joblib.load(
        BASE/'model.joblib'
    )


model = load_model()

schema = json.loads(
    (BASE/'schema.json').read_text()
)

metrics = json.loads(
    (BASE/'metrics.json').read_text()
)

hotel = pd.read_csv(
    BASE/'hotel_summary.csv'
)

monthly = pd.read_csv(
    BASE/'monthly_summary.csv'
)


# Q5: Hotel booking dashboard

st.title("Hotel Booking Analytics Dashboard")

st.caption(
    "Reservation Management Decision Support System"
)

total = int(hotel['Bookings'].sum())

cancelled = int(hotel['Cancelled'].sum())

not_cancelled = total-cancelled

cancellation_rate = cancelled/total

col1,col2,col3,col4 = st.columns(4)

col1.metric(
    "Total Bookings",
    f"{total:,}"
)

col2.metric(
    "Cancelled Bookings",
    f"{cancelled:,}"
)

col3.metric(
    "Non-Cancelled Bookings",
    f"{not_cancelled:,}"
)

col4.metric(
    "Cancellation Rate",
    f"{cancellation_rate:.2%}"
)

st.divider()


# Q5: Dashboard visualisations

left,right = st.columns(2)

with left:

    st.subheader("Bookings by Hotel Type")

    st.bar_chart(

        hotel.set_index('hotel')[
            ['Bookings','Cancelled']
        ]

    )

with right:

    st.subheader("Monthly Cancellation Rate")

    monthly['Cancellation Rate'] = (

        monthly['Cancelled']/

        monthly['Bookings']

    )

    st.line_chart(

        monthly.set_index(
            'arrival_date_month'
        )['Cancellation Rate']

    )

st.divider()


# Q5: Selected model and performance metrics

st.subheader("Selected Prediction Model")

st.write(metrics['model'])

cols = st.columns(
    len(metrics['test'])
)

for col,(name,value) in zip(

    cols,
    metrics['test'].items()

):

    col.metric(
        name,
        f"{value:.3f}"
    )

st.divider()


# Q5: Booking input fields

st.subheader("Enter Booking Details")

values = {}

with st.form("booking_form"):

    cols = st.columns(3)

    for i,(name,info) in enumerate(
        schema.items()
    ):

        with cols[i%3]:

            label = name.replace(
                '_',' '
            ).title()

            if info['type'] == 'category':

                values[name] = st.selectbox(

                    label,

                    info['options'],

                    index=info['options'].index(
                        info['default']
                    )

                )

            else:

                cast = (
                    int
                    if info['integer']
                    else float
                )

                values[name] = st.number_input(

                    label,

                    min_value=cast(info['min']),

                    max_value=cast(info['max']),

                    value=cast(info['default']),

                    step=1
                    if info['integer']
                    else 0.01

                )

    submitted = st.form_submit_button(
        "Predict Cancellation"
    )


# Q5: Cancellation prediction

if submitted:

    guest_count = sum(

        values.get(c,0)

        for c in [
            'adults','children','babies'
        ]

    )

    if guest_count <= 0:

        st.error("Enter at least one guest.")

    else:

        input_data = pd.DataFrame(

            [values],

            columns=list(schema)

        )

        prediction = int(
            model.predict(input_data)[0]
        )

        probability = float(

            model.predict_proba(
                input_data
            )[0,1]

        )

        st.subheader("Prediction Result")

        st.metric(

            "Estimated Cancellation Probability",

            f"{probability:.2%}"

        )

        st.progress(probability)

        if prediction == 1:

            st.warning(
                "Booking is likely to be cancelled."
            )

            st.write(
                "Recommendation: Contact the guest "
                "and reconfirm the reservation."
            )

        else:

            st.success(
                "Booking is unlikely to be cancelled."
            )

            st.write(
                "Recommendation: Maintain the reservation "
                "and prepare for guest arrival."
            )

st.divider()


# Q5: Managerial recommendations

st.subheader("Business Recommendations")

st.write(

    "1. Prioritise confirmation reminders "
    "for high-risk bookings."

)

st.write(

    "2. Monitor cancellation patterns "
    "across hotel types and months."

)

st.write(

    "3. Improve room inventory planning "
    "using cancellation probabilities."

)

st.write(

    "4. Review deposit and cancellation policies "
    "based on historical booking patterns."

)

st.write(

    "5. Improve revenue forecasting by "
    "accounting for expected cancellations."

)

st.caption(

    "Predictions are estimates, not guarantees. "
    "Faker-generated guest details are excluded "
    "from model training."

)
