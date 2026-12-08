from housekeeper.scripts.train_ppo_curriculum import final_rates


def episode(**changes):
    info = {"help_delivered_count": 0, "requests_ignored": 0, "falls_alerted_count": 0,
            "falls_ignored_count": 0, "person_asking_help": False, "help_waiting_time": 0.0,
            "person_fallen": False, "alert_active": False, "fall_waiting_time": 0.0}
    return {**info, **changes}


def test_pending_request_counts_as_not_attended():
    result = final_rates([episode(help_delivered_count=1),
                          episode(person_asking_help=True, help_waiting_time=12.0)])["help"]
    assert (result["done"], result["total"], result["pending"]) == (1, 2, 1)
    assert result["rate"] == 0.5 and result["pending_wait"] == 12.0


def test_pending_fall_counts_as_not_reported():
    result = final_rates([episode(person_fallen=True, fall_waiting_time=8.0)])["falls"]
    assert result["rate"] == 0.0 and result["pending"] == 1


def test_reported_fall_still_on_the_floor_is_not_counted_twice():
    result = final_rates([episode(falls_alerted_count=1, person_fallen=True,
                                  alert_active=True)])["falls"]
    assert (result["rate"], result["total"], result["pending"]) == (1.0, 1, 0)


def test_no_events():
    assert final_rates([episode()])["help"]["rate"] is None
