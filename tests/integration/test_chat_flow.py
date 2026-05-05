# tests/integration/test_chat_flow.py placeholder
def test_full_chat_flow(client):

    response = client.post(
        "/chat",
        json={"message": "Check leave balance"}
    )

    assert response.status_code == 200


def test_chat_it_issue(client):

    response = client.post(
        "/chat",
        json={"message": "My laptop is slow"}
    )

    assert response.status_code == 200


def test_chat_policy_query(client):

    response = client.post(
        "/chat",
        json={"message": "What is leave policy"}
    )

    assert response.status_code == 200


def test_chat_smalltalk(client):

    response = client.post(
        "/chat",
        json={"message": "hello"}
    )

    assert response.status_code == 200


def test_chat_multi_domain(client):

    response = client.post(
        "/chat",
        json={"message": "leave balance and laptop issue"}
    )

    assert response.status_code == 200