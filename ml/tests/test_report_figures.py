import math

import pytest

from kalori.report.figures import BUCKETS, curve_series, read_rows

CURVE_CSV = (
    "group,method,labels,meals,mape,log_mae,coverage90,log_mae_gain\n"
    "habit,personal,0,10,0.3,0.31,0.99,0.0\n"
    "habit,personal,3-4,10,0.2,0.21,0.97,0.1\n"
    "habit,personal,1-2,10,0.25,0.26,0.98,0.05\n"
    "habit,running_median,0,10,0.3,0.31,nan,0.0\n"
    "control,personal,0,10,0.2,0.22,0.99,0.0\n"
)


def write(tmp_path, text, name="a.csv"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def test_rows_are_parsed_with_numbers_and_nan(tmp_path):
    rows = read_rows(write(tmp_path, CURVE_CSV))
    assert rows[0]["log_mae"] == pytest.approx(0.31) and rows[0]["labels"] == "0"
    assert math.isnan(rows[3]["coverage90"])


def test_a_series_follows_the_bucket_order(tmp_path):
    lines = ["group,method,labels,meals,mape,log_mae,coverage90,log_mae_gain"]
    lines += [f"habit,personal,{b},10,0.3,{0.3 - 0.01 * i},0.9,0.0" for i, b in reversed(list(enumerate(BUCKETS)))]
    rows = read_rows(write(tmp_path, "\n".join(lines) + "\n"))
    xs, ys = curve_series(rows, "habit", "personal", "log_mae")
    assert BUCKETS == ("0", "1-2", "3-4", "5-9", "10+")
    assert xs == list(BUCKETS) and ys == pytest.approx([0.3, 0.29, 0.28, 0.27, 0.26])


def test_a_partial_or_unknown_bucket_set_is_an_error(tmp_path):
    rows = read_rows(write(tmp_path, CURVE_CSV))  # habit/personal: yalnız 0, 1-2, 3-4
    with pytest.raises(KeyError, match="beklenen"):
        curve_series(rows, "habit", "personal", "log_mae")


def test_the_bandit_figure_names_the_missing_cell(tmp_path):
    pytest.importorskip("matplotlib")
    from kalori.report.figures import plot_bandit

    head = "policy,meals,n,reward,taps,seconds,log_err,true_err,class_corrected,regret\n"
    csv_text = head + "rules,1-10,10,-0.7,4,10,0.1,0.1,0.2,0.1\nbandit,11-30,10,-0.6,4,9,0.1,0.1,0.2,0.1\n"
    with pytest.raises(KeyError, match="politika="):
        plot_bandit(write(tmp_path, csv_text), tmp_path / "x.png")


def test_an_unknown_method_or_group_is_an_error_not_an_empty_line(tmp_path):
    rows = read_rows(write(tmp_path, CURVE_CSV))
    with pytest.raises(KeyError):
        curve_series(rows, "habit", "yok", "log_mae")
    with pytest.raises(KeyError):
        curve_series(rows, "yok", "personal", "log_mae")


def test_a_missing_file_or_column_fails_loudly(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_rows(tmp_path / "yok.csv")
    rows = read_rows(write(tmp_path, CURVE_CSV))
    with pytest.raises(KeyError):
        curve_series(rows, "habit", "personal", "olmayan_kolon")


def test_the_figures_are_written_as_png(tmp_path):
    pytest.importorskip("matplotlib")  # CI'ın kurduğu bağımlılıklarda yok (report extra'sı)
    from kalori.report.figures import GROUPS, METHODS, plot_bandit, plot_learning_curve

    lines = ["group,method,labels,meals,mape,log_mae,coverage90,log_mae_gain"]
    for group in GROUPS:
        for k, method in enumerate(METHODS):
            for j, labels in enumerate(BUCKETS):
                coverage = "nan" if method.startswith("running") else "0.95"
                lines.append(f"{group},{method},{labels},10,0.3,{0.35 - 0.02 * j - 0.01 * k},{coverage},0.0")
    curve = write(tmp_path, "\n".join(lines) + "\n")
    out = tmp_path / "curve.png"
    plot_learning_curve(curve, out)
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    bandit = write(
        tmp_path,
        "policy,meals,n,reward,taps,seconds,log_err,true_err,class_corrected,regret\n"
        "rules,1-10,10,-0.7,4.0,10.5,0.17,0.14,0.22,0.16\n"
        "bandit,1-10,10,-0.7,4.0,10.5,0.17,0.14,0.22,0.16\n"
        "rules,11-30,10,-0.6,3.8,10.3,0.14,0.12,0.22,0.17\n"
        "bandit,11-30,10,-0.6,3.6,9.3,0.14,0.13,0.22,0.15\n",
        "bandit.csv",
    )
    out2 = tmp_path / "bandit.png"
    plot_bandit(bandit, out2)
    assert out2.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_the_policy_experiment_can_write_its_table_as_csv(tmp_path):
    from kalori.sim.policy_run import write_table

    rows = [{"policy": "rules", "meals": "1-10", "n": 10, "reward": -0.7, "taps": 4.0, "seconds": 10.0}]
    path = tmp_path / "t.csv"
    write_table(path, rows)
    assert b"\r" not in path.read_bytes() and path.read_text(encoding="utf-8").startswith("policy,meals")
