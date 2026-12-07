"""The final run's series and bounds figures drawn on the 10% variant (scripts/real_book10_figures.py)."""
import real_book10_figures


def test_draws_the_final_run_figures_on_the_committed_10_percent_outputs(monkeypatch):
    import real_figures
    saved = []
    monkeypatch.setattr(real_figures, '_save', lambda fig, name: saved.append(name))
    real_book10_figures.figures_like_the_final_run()
    assert saved == ['real_book10_series', 'real_book10_bounds']
    assert real_figures._save.__name__ == '<lambda>'          # the monkeypatched recorder is restored
