import pandas as pd
import matplotlib.pyplot as plt

base = "save/cifar100/mobile_iidFalse_num100_C0.1_le4_m0.9_wd0.0/shard10_sdr0.0/run1"

babu_csv = f"{base}/local_upt_body_aggr_body/results.csv"
avg_csv  = f"{base}/local_upt_full_aggr_full/results.csv"

df_babu = pd.read_csv(babu_csv)
df_avg  = pd.read_csv(avg_csv)

print(df_babu.columns)
print(df_avg.columns)

# 보통 columns = ['epoch','loss_avg','loss_test','acc_test','best_acc'] 형태
x_babu = df_babu["epoch"]
x_avg  = df_avg["epoch"]

plt.figure()
plt.plot(x_avg, df_avg["acc_test"], label="FedAvg (full/full)")
plt.plot(x_babu, df_babu["acc_test"], label="FedBABU (body/body)")
plt.xlabel("Round")
plt.ylabel("Test Accuracy")
plt.legend()
plt.show()

plt.figure()
plt.plot(x_avg, df_avg["loss_test"], label="FedAvg (full/full)")
plt.plot(x_babu, df_babu["loss_test"], label="FedBABU (body/body)")
plt.xlabel("Round")
plt.ylabel("Test Loss")
plt.legend()
plt.show()