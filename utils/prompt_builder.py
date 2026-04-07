from typing import Any


def build_prompt(issue_type: str, severity: str, blip_caption: str, detections: list[dict[str, Any]]) -> str:
    detections_text = ", ".join(
        f"{item['label']} ({item['confidence']})" for item in detections
    ) or "No confident detections"

    return (
        "You are a civic issue analysis assistant. "
        "Write a concise, practical report for a city operations team.\n\n"
        f"Issue type: {issue_type}\n"
        f"Severity: {severity}\n"
        f"Image caption: {blip_caption}\n"
        f"Detected objects: {detections_text}\n\n"
        "Return 3 short parts: summary, likely cause, and recommended action."
    )
