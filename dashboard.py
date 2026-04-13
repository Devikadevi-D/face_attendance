import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import os
st.title("📊 AI Attendance Dashboard")

# Load data


file_path = os.path.join(os.getcwd(), "attendance.csv")

if not os.path.exists(file_path):
    st.error("attendance.csv file not found!")
    st.stop()

df = pd.read_csv(file_path, on_bad_lines='skip')

# ✅ AUTO FIX columns
if df.shape[1] == 2:
    df.columns = ["Name", "Time"]
elif df.shape[1] == 3:
    df.columns = ["Name", "Time", "Date"]
else:
    st.error("Invalid CSV format!")
    st.stop()

# Show table
st.subheader("📋 Attendance Records")
st.dataframe(df)

# Total entries
st.subheader("📈 Summary")
total = len(df)
unique_students = df['Name'].nunique()

st.write(f"Total Attendance Entries: {total}")
st.write(f"Unique Students: {unique_students}")

# Count per student
count_data = df['Name'].value_counts()

# Bar chart
st.subheader("📊 Attendance Count (Bar Chart)")
st.bar_chart(count_data)

# Pie chart
st.subheader("🥧 Attendance Distribution (Pie Chart)")
fig, ax = plt.subplots()
ax.pie(count_data, labels=count_data.index, autopct='%1.1f%%')
ax.axis('equal')
st.pyplot(fig)