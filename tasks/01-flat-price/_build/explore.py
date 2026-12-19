import sys,time
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd,numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor,HistGradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from pathlib import Path
T=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(T.parents[1]))
from lab.check import mape
t=pd.read_csv(T/'data/train.csv');h=pd.read_csv(T/'data/hidden.csv')
F1=['area'];F2=['area','rooms','kitchen_area','level','levels','building_type','new_building'];F3=F2+['dist_km'];F4=F3+['geo_lat','geo_lon']
runs=[('прямая: площадь',LinearRegression(),F1),('прямая: всё кроме места',LinearRegression(),F2),('прямая: + до центра',LinearRegression(),F3),
('дерево',DecisionTreeRegressor(max_depth=10,random_state=0),F4),('соседи k=10',make_pipeline(StandardScaler(),KNeighborsRegressor(10)),F4),
('лес',RandomForestRegressor(200,n_jobs=-1,random_state=0),F4),('бустинг',HistGradientBoostingRegressor(random_state=0),F4)]
for name,m,F in runs:
    s=time.time();m.fit(t[F],t.price);fit=time.time()-s
    p=m.predict(h[F]);e=np.abs(p-h.price)
    print(f'{name:26s} MAPE {mape(h.price,p):5.1f}%  медиана ошибки {np.median(e)/1e6:5.2f} млн  обучение {fit:5.2f} с')
# log target for linear
m=LinearRegression().fit(t[F3],np.log(t.price));p=np.exp(m.predict(h[F3]));print('прямая лог +центр', round(mape(h.price,p),1))
print(t.price.describe().round(0))
