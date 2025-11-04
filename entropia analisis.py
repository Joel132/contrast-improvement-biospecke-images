import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
sem_ori_avd = pd.read_csv("avd_metricas.csv")
fig=plt.figure(figsize=(20,10))
fig.suptitle("Entropia")
grupos = sem_ori_avd.groupby(["Grupo"])
por=grupos.get_group("poroto")
lec=grupos.get_group("lechuga")
plt.subplot(121)
plt.scatter(lec["config"],lec["entropia dif"])
plt.plot(["p0_f0_3_v","p1_f1_4_v"],[5.296000,5.296000],"r")
plt.title("Lechuga")
plt.subplot(122)
plt.scatter(por[por["germino"]==True]["config"],por[por["germino"]==True]["entropia dif"])
plt.scatter(por[por["germino"]==False]["config"],por[por["germino"]==False]["entropia dif"],marker='x')
plt.title("Poroto")
plt.plot(["p0_f0_3_v","p1_f1_4_v"],[6.029247,6.029247],"r")