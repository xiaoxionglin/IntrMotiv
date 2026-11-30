from score import first_discovery, score_suffix


def test_requested_winner_at_deadline_and_censored_terminal():
    start = dict(source=0, repeat=0, prefix=[])
    path = [0]+[None]*255+[1]
    known = {r["goal"]:r for r in score_suffix(17,start,path,False)}
    assert (known[1]["event"],known[1]["first_time"]) == ("hit",256)
    assert (known[2]["event"],known[2]["restricted_time_upper"]) == ("miss",256)
    censored = {r["goal"]:r for r in score_suffix(17,start,[0,2,None],True)}
    assert censored[2]["event"] == "hit" and censored[2]["first_time"] == 1
    assert censored[1]["event"] == "unknown"
    assert [censored[1]["restricted_time_lower"],censored[1]["restricted_time_upper"]]==[3,256]


def test_earliest_retained_detection_certifies_future_hit_but_not_a_return():
    bank = {17:[dict(source=0,repeat=0,prefix=[]),dict(source=1,repeat=0,prefix=[1]*3)]}
    outcomes = {(r["source"],r["goal"]):r for r in first_discovery(bank,{17:512})}
    assert outcomes[0,1]["first_time"] == 3
    assert outcomes[1,0]["event"] == "unknown"
    assert outcomes[1,2]["event"] == "miss"
