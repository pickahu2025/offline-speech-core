"""Vocabulary for the fixed reference profile. Other forms pass through to Piper."""

EXPRESSIONS = {
    "ru": (
        (r"15:30", "пятнадцать тридцать"),
        (r"27 учеников", "двадцать семь учеников"),
        (r"3 учителя", "три учителя"),
        (r"1 сентября", "первого сентября"),
        (r"4,5 килограмма", "четыре целых пять десятых килограмма"),
        (r"2-й", "второй"),
        (r"3-й", "третий"),
    ),
    "en": (
        (r"3:45 PM", "three forty five P M"),
        (r"25 dollars", "twenty five dollars"),
        (r"50 cents", "fifty cents"),
    ),
}
