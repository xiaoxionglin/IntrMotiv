from analyze import audit


def route(command, winners):
    times = [None]*16
    for i, winner in enumerate(winners):
        if times[winner] is None:
            times[winner] = i
    return dict(source=0, repeat=0, policy="fixed", goal=command, elapsed=len(winners)-1,
                first_winner_times=times)


def test_shared_order_and_direct_paths():
    # Truncating one shared path at each requested winner cannot confer steering.
    common = [route(g,range(g+1)) for g in range(16)]
    assert audit(common)["fewest_rivals"]["paired_first"] == 0
    direct = [route(g,[0,g]) for g in range(1,16)]
    assert audit(direct)["fewest_rivals"]["paired_first"] == 1


def test_unwitnessed_target_stays_in_denominator():
    result = audit([route(4,[0,4])])["fastest"]
    assert result["eligible"] == 15 and result["witnessed"] == 1
    assert result["complete_starts"] == result["order_comparisons"] == 0
    assert result["paired_first"] is None
