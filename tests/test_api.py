import pytest
from fastapi.testclient import TestClient
from api.main import app
SAMPLE={"age":45,"workclass":"Private","fnlwgt":100000,"education":"Masters","education-num":14,"marital-status":"Married-civ-spouse","occupation":"Exec-managerial","relationship":"Husband","race":"White","sex":"Male","capital-gain":0,"capital-loss":0,"hours-per-week":50,"native-country":"United-States"}
@pytest.fixture(scope="module")
def c():
    with TestClient(app) as client: yield client
def post(c,**kw): return c.post("/api/demo-score",json={"features":{**SAMPLE,**kw}})
def test_home(c): assert c.get("/").status_code==200
def test_health(c): assert c.get("/health").json()["model_loaded"] is True
def test_valid(c):
    r=post(c); assert r.status_code==200 and r.json()["prediction"] in (">50K","<=50K")
def test_missing(c): assert c.post("/api/demo-score",json={"features":{"age":30}}).status_code==422
def test_empty(c): assert post(c,workclass="").status_code==422
def test_type(c): assert post(c,age="abc").status_code==422
def test_age_range(c): assert post(c,age=10).status_code==422
def test_negative(c): assert post(c,**{"capital-gain":-1}).status_code==422
def test_infinite(c): assert post(c,**{"capital-gain":"inf"}).status_code==422
def test_unknown_category(c): assert post(c,workclass="abcxyz").status_code==422
