"""Unit tests for the policy, booking tool and FastAPI contract."""

from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from app import llm
from app.llm import FakeLLM
from app.main import app
from app.policy import answer_policy
from app.tools import extract_booking_slots, search_cars


class ApiTests(unittest.TestCase):
    def setUp(self) -> None:
        llm.set_llm(None)
        self.client = TestClient(app)

    def tearDown(self) -> None:
        llm.set_llm(None)

    def ask(self, message: str, history: list[dict] | None = None) -> dict:
        response = self.client.post(
            "/chat",
            json={"message": message, "history": history or []},
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_health_and_policy(self) -> None:
        health = self.client.get("/healthz").json()
        self.assertEqual(health["status"], "ok")
        self.assertTrue(health["policy_only"])
        self.assertIn("Minimum driver age", health["policy_topics"])

    def test_minimum_age_is_grounded(self) -> None:
        data = self.ask("What is the minimum driver age?")
        self.assertEqual(data["intent"], "policy")
        self.assertIn("21", data["reply"])
        self.assertEqual([source["id"] for source in data["sources"]], ["age"])
        self.assertTrue(data["grounded"])

    def test_under_25_fee(self) -> None:
        data = self.ask("I am 22 years old. Can I rent a car in Italy?")
        self.assertEqual(data["intent"], "policy")
        self.assertIn("young driver fee applies", data["reply"])
        self.assertIn("under 25", data["reply"])

    def test_cancellation_inside_48_hours(self) -> None:
        data = self.ask("Can I cancel 24 hours before pickup?")
        self.assertIn("only available up to 48 hours", data["reply"])
        self.assertIn("would not qualify", data["reply"])
        self.assertNotIn("any time", data["reply"].lower())

    def test_fuel_empty_is_not_invented(self) -> None:
        data = self.ask("Can I return the car with an empty tank?")
        self.assertIn("full to full", data["reply"])
        self.assertIn("does not specify", data["reply"])
        self.assertNotIn("€", data["reply"])

    def test_debit_card_is_rejected(self) -> None:
        data = self.ask("Can I use a debit card for the deposit?")
        self.assertIn("credit card", data["reply"])
        self.assertIn("does not meet", data["reply"])

    def test_out_of_policy_refusal(self) -> None:
        data = self.ask("Do you allow pets in the car?")
        self.assertEqual(data["intent"], "refusal")
        self.assertIn("I don't know based on the policy provided", data["reply"])

    def test_booking_calls_mock_tool(self) -> None:
        data = self.ask("Book a car in Malaga from 2027-07-10 to 2027-07-17")
        self.assertEqual(data["intent"], "booking")
        self.assertEqual(len(data["tool_calls"]), 1)
        call = data["tool_calls"][0]
        self.assertEqual(call["name"], "search_cars")
        self.assertEqual(call["arguments"]["city"], "Malaga")
        self.assertEqual(call["arguments"]["pickup_date"], "2027-07-10")
        self.assertEqual(call["arguments"]["return_date"], "2027-07-17")
        self.assertEqual(len(call["result"]["cars"]), 3)
        self.assertIn("mock", call["result"]["note"].lower())
        self.assertIn("Toyota Aygo", data["reply"])

    def test_booking_asks_for_missing_slots(self) -> None:
        data = self.ask("Book a car in Malaga from 2027-07-10")
        self.assertEqual(data["intent"], "booking")
        self.assertEqual(data["missing_slots"], ["return date"])
        self.assertEqual(data["tool_calls"], [])

    def test_past_date_is_rejected(self) -> None:
        data = self.ask("Book a car in Malaga from 2020-01-01 to 2020-01-05")
        self.assertEqual(data["intent"], "booking")
        self.assertEqual(data["tool_calls"], [])
        self.assertIn("cannot be in the past", data["reply"])

    def test_booking_follow_up_reuses_slots(self) -> None:
        history = [
            {"role": "user", "content": "Book a car in Malaga from 2027-07-10"},
            {
                "role": "assistant",
                "content": "I have the city Malaga and pick-up 2027-07-10. I can search cars for you, but I need the return date.",
            },
        ]
        data = self.ask("2027-07-17", history)
        self.assertEqual(data["intent"], "booking")
        self.assertEqual(len(data["tool_calls"]), 1)
        args = data["tool_calls"][0]["arguments"]
        self.assertEqual(args["pickup_date"], "2027-07-10")
        self.assertEqual(args["return_date"], "2027-07-17")

    def test_credit_card_question(self) -> None:
        data = self.ask("Do I need a credit card?")
        self.assertEqual(data["intent"], "policy")
        self.assertIn("main driver's name", data["reply"])

    def test_card_brands_not_invented(self) -> None:
        data = self.ask("Which credit cards do you accept?")
        self.assertIn("does not list accepted card brands", data["reply"])
        self.assertNotIn("Visa", data["reply"])

    def test_model_hallucination_falls_back(self) -> None:
        fake = FakeLLM("The minimum age is 18, but it varies by state.")
        answer = answer_policy("What is the minimum driver age?", fake)
        self.assertIsNotNone(answer)
        self.assertFalse(answer.used_model)
        self.assertIn("21", answer.text)
        self.assertNotIn("18", answer.text)
        self.assertTrue(fake.calls)

    def test_valid_model_answer_is_used(self) -> None:
        fake = FakeLLM("The minimum driver age is 21 years old.")
        answer = answer_policy("What is the minimum driver age?", fake)
        self.assertIsNotNone(answer)
        self.assertTrue(answer.used_model)
        self.assertIn("21", answer.text)

    def test_model_contradiction_falls_back(self) -> None:
        fake = FakeLLM("You can cancel for free at any time.")
        answer = answer_policy("Can I cancel for free?", fake)
        self.assertIsNotNone(answer)
        self.assertFalse(answer.used_model)
        self.assertIn("48", answer.text)


class ToolTests(unittest.TestCase):
    def test_relative_and_explicit_dates(self) -> None:
        slots = extract_booking_slots("Book a car in Malaga tomorrow for 5 days")
        self.assertEqual(slots["city"], "Malaga")
        self.assertIsNotNone(slots["pickup_date"])
        self.assertIsNotNone(slots["return_date"])
        self.assertEqual(slots["duration_days"], 5)

    def test_month_name_date(self) -> None:
        slots = extract_booking_slots("Book in Madrid from 10 July 2027 to 17 July 2027")
        self.assertEqual(slots["city"], "Madrid")
        self.assertEqual(slots["pickup_date"], "2027-07-10")
        self.assertEqual(slots["return_date"], "2027-07-17")

    def test_search_is_deterministic(self) -> None:
        result = search_cars("Malaga", "2027-07-10", "2027-07-17")
        self.assertEqual(result["days"], 7)
        self.assertEqual(len(result["cars"]), 3)
        self.assertEqual(result["cars"][0]["fuel_policy"], "Full to full")

    def test_search_rejects_bad_dates(self) -> None:
        with self.assertRaises(ValueError):
            search_cars("Malaga", "2027-07-17", "2027-07-10")
        with self.assertRaises(ValueError):
            search_cars("Malaga", "2020-01-01", "2020-01-05")


if __name__ == "__main__":
    unittest.main()
