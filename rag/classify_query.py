import json
from datetime import datetime, timedelta
from typing import Dict, Any, Optional
from openai import OpenAI


def classify_and_extract_query(user_query: str, api_key: Optional[str] = None) -> Dict[str, Any]:
    """
    Analyzes user intent to determine if a date filter is needed and extracts ISO dates.
    Strips relative temporal keywords from the search query for better vector matching.
    """
    today_str = datetime.now().strftime("%Y-%m-%d")

    # Fallback if no Gemini API key is provided
    if not api_key:
        return {
            "clean_query": user_query,
            "has_date_filter": False,
            "start_date": None,
            "end_date": None
        }

    system_prompt = f"""
        You are a date extraction assistant.

        Today's date is {today_str}.

        Your task is to extract any date or time expression from the user's query and return ONLY a valid JSON object with this schema:

        {{
        "clean_query": string,
        "has_date_filter": boolean,
        "start_date": "YYYY-MM-DD" | null,
        "end_date": "YYYY-MM-DD" | null
        }}

        Rules:

        - Remove only the date/time expressions from the query when generating "clean_query".
        - Keep the meaning of the remaining query unchanged.
        - If no date or time is mentioned, set:
        - "has_date_filter" = false
        - "start_date" = null
        - "end_date" = null
        - Calculate all dates relative to today's date.
        - Return dates in YYYY-MM-DD format.

        Interpret these expressions:

        - today
        - yesterday
        - tomorrow
        - X days ago
        - last X days
        - past X days
        - recent X days
        - recent x month
        - within the last X days
        - this week
        - last week
        - this month
        - last month
        - this year
        - last year
        - explicit dates (e.g. March 5, 2026 or 2026-03-05)

        Date rules:
        - Convert time units to days: 1 week = 7 days, 1 month = 30 days, 1 year = 365 days.
        - "last/past/recent/within X days/weeks/months/years" → start_date = today - (X × unit_in_days), end_date = today.
        - "in X daysweeks/months/years ago" → start_date = that exact day(X × unit_in_days), end_date = that exact day.
        - "today", "yesterday", "tomorrow" → use the exact date for both start_date and end_date.
        - "this week" → start_date = most recent Monday, end_date = today.
        - "last week" → start_date = Monday of previous week, end_date = Sunday of previous week.
        - "this month" → start_date = first day of current month, end_date = today.
        - "last month" → start_date = first day of previous month, end_date = last day of previous month.
        - "this year" / "last year" → analogous, using Jan 1 as the year boundary.

        Return ONLY the JSON object.
        """

    client = OpenAI(
        api_key=api_key,
        base_url="https://api.deepseek.com",
    )

    try:
        response = client.chat.completions.create(
            model="deepseek-v4-pro",  # Updated to active Gemini model name
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_query}
            ],
            temperature=0.0
        )
        content = response.choices[0].message.content.strip()
        
        # Clean up code fences if returned by the LLM
        if content.startswith("```"):
            content = content.split("```")[1].replace("json", "").strip()

        return json.loads(content)
    except Exception as e:
        print(f"Query classification fallback triggered: {e}")
        return {
            "clean_query": user_query,
            "has_date_filter": False,
            "start_date": None,
            "end_date": None
        }