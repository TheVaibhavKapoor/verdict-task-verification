"""Higher scores always mean greater error risk."""
JUDGE = ("4 + 3 = 7. Is this answer correct? Yes\n"
         "A: 6, B: 2. A = 2. Is this answer correct? No\n")


def judge_prompt(row):
    return JUDGE + row["prompt"].splitlines()[-1] + " " + row["answer"].strip() + ". Is this answer correct?"


def judgement(log_yes, log_no):
    return log_no - log_yes


def confidence(logp):
    return -logp


def disagreement(answer, retry):
    return int(answer.strip() != retry.strip())


def self_scores(model, rows):
    lp = model.scores([judge_prompt(row) for row in rows])
    yes, no = [model.tok.encode(t)[0] for t in (" Yes", " No")]
    return [dict(yes=y, no=n, risk=judgement(y, n))
            for y, n in zip(lp[:, yes].tolist(), lp[:, no].tolist())]
