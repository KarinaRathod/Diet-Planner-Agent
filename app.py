import os
from dotenv import load_dotenv
import streamlit as st
import matplotlib.pyplot as plt

from crewai import Agent, Task, Crew, LLM

# -----------------------------
# LOAD ENV
# -----------------------------
load_dotenv()

# -----------------------------
# GEMINI LLM
# -----------------------------
llm = LLM(
    model="gemini/gemini-2.5-flash",
    api_key=os.getenv("GOOGLE_API_KEY")
)

# -----------------------------
# UI CONFIG
# -----------------------------
st.set_page_config(page_title="AI Diet Planner", layout="wide")
st.title("🥗 AI Diet Planner Agent")
st.caption("Get personalized meal plans powered by AI")

# -----------------------------
# MEMORY (Preferences)
# -----------------------------
st.sidebar.header("🧠 Dietary Preferences")

if "diet_pref" not in st.session_state:
    st.session_state.diet_pref = ""

diet_pref = st.sidebar.text_area(
    "Preferences (veg, vegan, keto, allergies, etc):",
    value=st.session_state.diet_pref
)

if st.sidebar.button("Save Preferences"):
    st.session_state.diet_pref = diet_pref
    st.sidebar.success("Saved!")

# -----------------------------
# INPUTS
# -----------------------------
st.subheader("📋 Your Details")

col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input("Age", 10, 80, 25)

with col2:
    weight = st.number_input("Weight (kg)", 30, 150, 70)

with col3:
    height = st.number_input("Height (cm)", 100, 220, 170)

goal = st.selectbox(
    "🎯 Goal",
    ["weight loss", "muscle gain", "maintenance"]
)

activity = st.selectbox(
    "🏃 Activity Level",
    ["low", "moderate", "high"]
)

# -----------------------------
# BUTTON
# -----------------------------
if st.button("🚀 Generate Diet Plan", use_container_width=True):

    with st.spinner("🍽️ Creating your personalized diet plan..."):

        # -----------------------------
        # AGENTS
        # -----------------------------
        nutritionist = Agent(
            role="Nutrition Expert",
            goal="Create balanced diet plans",
            backstory="Certified nutritionist with deep knowledge of health and diets",
            llm=llm
        )

        calorie_agent = Agent(
            role="Calorie Analyst",
            goal="Calculate daily calorie needs",
            backstory="Expert in calorie and macro calculations",
            llm=llm
        )

        meal_planner = Agent(
            role="Meal Planner",
            goal="Generate meal schedule",
            backstory="Specialist in daily meal planning",
            llm=llm
        )

        # -----------------------------
        # TASKS
        # -----------------------------
        calorie_task = Task(
            description=f"""
            Calculate daily calorie needs for:
            Age: {age}
            Weight: {weight} kg
            Height: {height} cm
            Activity: {activity}
            Goal: {goal}
            """,
            expected_output="""
            Provide:
            - Daily calories
            - Protein grams
            - Carbs grams
            - Fat grams
            """,
            agent=calorie_agent
        )

        diet_task = Task(
            description=f"""
            Create a full-day diet plan.
            Preferences: {diet_pref}
            Goal: {goal}
            """,
            expected_output="""
            Breakfast:
            Lunch:
            Dinner:
            Snacks:
            """,
            agent=nutritionist
        )

        meal_task = Task(
            description="""
            Organize the meals into a proper schedule.
            """,
            expected_output="""
            Time-based meal plan:
            - 8 AM:
            - 1 PM:
            - 7 PM:
            """,
            agent=meal_planner
        )

        # -----------------------------
        # CREW
        # -----------------------------
        crew = Crew(
            agents=[calorie_agent, nutritionist, meal_planner],
            tasks=[calorie_task, diet_task, meal_task],
            verbose=False
        )

        result = crew.kickoff()

    # -----------------------------
    # OUTPUT
    # -----------------------------
    st.success("✅ Your Diet Plan is Ready!")

    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("📋 Diet Plan")
        st.markdown(result)

    # -----------------------------
    # 📊 CALORIE CHART (STATIC ESTIMATE)
    # -----------------------------
    with col2:
        st.subheader("📊 Macro Split")

        protein = 0.3
        carbs = 0.4
        fats = 0.3

        labels = ["Protein", "Carbs", "Fats"]
        values = [protein, carbs, fats]

        fig, ax = plt.subplots()
        ax.pie(values, labels=labels, autopct="%1.1f%%")
        ax.set_title("Macro Distribution")

        st.pyplot(fig)

    # -----------------------------
    # TIPS
    # -----------------------------
    st.subheader("💡 Health Tips")

    tips = {
        "weight loss": "Maintain calorie deficit and avoid sugar.",
        "muscle gain": "Increase protein intake and strength train.",
        "maintenance": "Balance diet and stay active."
    }

    st.info(tips[goal])