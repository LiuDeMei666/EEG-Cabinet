from __future__ import annotations

import pytest

from brainagent.output_quality import extract_agent_output


def test_case2_accepts_emotion_biomarker_tool_output():
    result = {
        "trace": [
            {
                "event": "tool_end",
                "tool": "EmotionBiomarkerExtractor",
                "result": {
                    "per_channel": {
                        "F3": {
                            "beta_alpha_ratio": 0.5,
                            "theta_beta_ratio": 2.0,
                        },
                        "F4": {
                            "beta_alpha_ratio": 1.0,
                            "theta_beta_ratio": 4.0,
                        },
                    }
                },
            }
        ]
    }
    extracted = extract_agent_output(2, result)
    assert extracted["alpha_beta_ratio"] == pytest.approx(1.5)
    assert extracted["theta_beta_ratio"] == pytest.approx(3.0)
