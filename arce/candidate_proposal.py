"""
============================================================
ARCE

Candidate Proposal Generator (CPG)

Stage 1

Author : Supriya Rao
============================================================
"""

import pandas as pd


class CandidateProposal:

    def __init__(
        self,
        window_sizes=(1.5, 2.0, 2.5, 3.0, 3.5),
        stride=0.5
    ):

        self.window_sizes = window_sizes
        self.stride = stride

    def generate(self, audio, sr):

        duration = len(audio) / sr

        candidates = []

        candidate_id = 1

        for window in self.window_sizes:

            start = 0.0

            while start + window <= duration:

                candidates.append({

                    "candidate_id":
                        f"P{candidate_id:06d}",

                    "start_time":
                        round(start, 3),

                    "end_time":
                        round(start + window, 3),

                    "duration":
                        round(window, 3)

                })

                candidate_id += 1

                start += self.stride

        return pd.DataFrame(candidates)