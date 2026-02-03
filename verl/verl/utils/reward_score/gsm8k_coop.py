import re

_SOLUTION_CLIP_CHARS = 300


def extract_solution(solution_str, method="strict"):
    assert method in ["strict", "flexible"]

    # Optimization: Regular expression matching on very long strings can be slow.
    # For math problems, the final answer is usually at the end.
    # We only match on the last 300 characters, which is a safe approximation for 300 tokens.
    if len(solution_str) > _SOLUTION_CLIP_CHARS:
        solution_str = solution_str[-_SOLUTION_CLIP_CHARS:]

    if method == "strict":
        # this also tests the formatting of the model
        solutions = re.findall("#### (\\-?[0-9\\.\\,]+)", solution_str)
        if len(solutions) == 0:
            final_answer = None
        else:
            # take the last solution
            final_answer = solutions[-1].replace(",", "").replace("$", "")
    elif method == "flexible":
        answer = re.findall("(\\-?[0-9\\.\\,]+)", solution_str)
        final_answer = None
        if len(answer) == 0:
            # no reward is there is no answer
            pass
        else:
            invalid_str = ["", "."]
            # find the last number that is not '.'
            for final_answer in reversed(answer):
                if final_answer not in invalid_str:
                    break
    return final_answer

def compute_coop_reward(solution_str, ground_truth, method="strict", format_score=0.0, score=1.0):
    """
    Args:
        solution_str: 
    """
    # 1.  Agent B （）
    #  "Round 2: Agent B: ... #### [Answer]"
    #  #### 
    answer = extract_solution(solution_str=solution_str, method=method)
    
    # 2. ： 1.0， 0
    ground_truth = str(ground_truth).replace(",", "")
    is_correct = (final_answer == ground_truth)
    
    if not is_correct:
        return 0.0
    
    # --- ， ---
    reward = 1.0
    
    # 3.  (Progression Bonus)
    #  Agent B “”（）
    # ， A ，
    parts = solution_str.split("Round 2")
    round_1_str = parts[0]
    r1_answer = re.search(r"####\s*(\-?[0-9\.\,]+)", round_1_str)
    
    if r1_answer and r1_answer.group(1).replace(",", "") != ground_truth:
        reward += 0.2  # “”
        
    # 4.  (Efficiency Penalty)
    # ，， Token 
    total_tokens = len(solution_str.split())
    #  400 
    if total_tokens > 400:
        reward -= min(0.1, (total_tokens - 400) * 0.001)
        
    return reward