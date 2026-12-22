"""Exercise context help on changing pages, inside dialogs and on small screens."""
from field_browser_flow import run_browser


def test_help(page, url):
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.set_default_timeout(10000)
    page.goto(url, wait_until="networkidle")
    q = page.locator
    q(".data-recipe summary").click()
    assert "Timestamp,Animal_ID,Acc_x,Acc_y,Acc_z" in q(".data-recipe").inner_text()
    q('nav a[href="#training"]').click()
    rounds = q('[data-train="rounds"]')
    rounds.hover()
    q("#field-tip").wait_for()
    assert "boosting steps" in q("#field-tip").inner_text()
    assert rounds.get_attribute("aria-describedby") == "field-tip"
    page.keyboard.press("Escape")
    assert not q("#field-tip").count()
    assert not rounds.get_attribute("aria-describedby")

    # The same guide can be opened by keyboard, without starting a job.
    rounds.focus()
    page.keyboard.press("Tab")
    q("#field-tip").wait_for()
    assert "tree depth" in q("#field-tip").inner_text()
    page.keyboard.press("Escape")
    q('[data-topic="fit"]').press("Enter")
    assert "Learning rate" in q("#field-reference").inner_text()
    page.keyboard.press("Escape")
    assert q('[data-topic="fit"]').evaluate("el => el === document.activeElement")
    assert q('[data-action="run"]').is_disabled()

    q('[data-action="upload"]').click()
    q("#modal .field-info").click()
    assert "Source Hz" in q("#field-reference").inner_text()
    q("#field-reference button").click()
    assert q("#modal").is_visible()
    q("#modal .close").click()
    q('[data-action="synthetic"]').click()
    q('[data-key="animal"]').first.hover()
    q("#field-tip").wait_for()
    assert "biological ID" in q("#field-tip").inner_text()
    assert q('[data-action="run"]').is_enabled()

    page.set_viewport_size({"width": 375, "height": 800})
    q('.minor a[href="#setup"]').click()
    q('[data-topic="benchmark"]').click()
    assert "real time" in q("#field-reference").inner_text()
    assert q("#field-reference").evaluate("el => el.scrollWidth <= el.clientWidth + 1")
    q("#field-reference button").click()
    q('#field-guide').click()
    assert "Run benchmark" in q("#field-reference").inner_text()
    assert not errors, errors
    print("PASS section guides, keyboard and hover help, nested dialogs and mobile access")


if __name__ == "__main__":
    run_browser(test_help)
