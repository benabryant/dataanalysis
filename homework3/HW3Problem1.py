import numpy as np
import matplotlib.pyplot as plt
import os

np.random.seed(42)

def make_data(d,n,test_size=2000):
    Xtr = np.random.randn(n,d)
    Xtr[:,0] = Xtr[:,0]/20
    th_star = np.random.randn(d)
    ytr = Xtr@th_star + np.random.randn(n)*0.3

    Xte = np.random.randn(test_size,d)
    Xte[:,0] = Xte[:,0]/20
    yte = Xte@th_star + np.random.randn(test_size)*0.3

    return Xtr,ytr,Xte,yte,th_star

def loss(X,y,th):
    return np.sum((X@th-y)**2)

def test_err(X,th,th_star):
    return np.mean((X@th - X@th_star)**2)

def norm_loss(X,y,th):
    return np.linalg.norm(X@th-y)**2 / np.linalg.norm(y)**2

def solve_ls(X,y):
    return np.linalg.inv(X.T@X)@X.T@y

def grad(X,y,th):
    return 2*X.T@(X@th-y)

def gd(X,y,a,iters,th0=None):
    if th0 is None:
        th = np.zeros(X.shape[1])
    else:
        th = th0.copy()
    ls = []
    for i in range(iters):
        ls.append(loss(X,y,th))
        th = th - a*grad(X,y,th)
    return th,ls

def sgd(X,y,a,iters,th0=None):
    if th0 is None:
        th = np.zeros(X.shape[1])
    else:
        th = th0.copy()
    n = X.shape[0]
    ls = []
    for t in range(iters):
        if t%100==0:
            ls.append(loss(X,y,th))
        i = np.random.randint(n)
        g = 2*X[i]*(X[i]@th-y[i])
        th = th - a*g
    return th,ls

def ridge(X,y,l):
    d = X.shape[1]
    return np.linalg.inv(X.T@X + l*np.eye(d))@X.T@y


print("problem 1")

d=20
n=2000
Xtr,ytr,Xte,yte,th_star = make_data(d,n)

print("\nclosed form")
th_hat = solve_ls(Xtr,ytr)
print("train loss:",loss(Xtr,ytr,th_hat))
print("zero loss:",loss(Xtr,ytr,np.zeros(d)))

print("test loss:",test_err(Xte,th_hat,th_star))

print("\ntheta check")
print(th_star[:5])
print(th_hat[:5])
print("diff norm:",np.linalg.norm(th_hat-th_star))

print("\ngd step sizes")
steps=[7e-5,3.5e-4,7e-4]
plt.figure()
for a in steps:
    th,ls = gd(Xtr,ytr,a,20)
    plt.plot(ls,label=str(a))
    print("alpha: ",a,", final: ",ls[-1])
plt.legend()
plt.savefig("gd_step_sizes.png")
plt.close()

print("\nsgd")
steps=[0.0005,0.005,0.01]
plt.figure()
best_a=None
best_l=1e18
for a in steps:
    th,ls = sgd(Xtr,ytr,a,20000)
    fin = loss(Xtr,ytr,th) # TODO: should this be Xtr, ytr or Xte, yte?
    plt.plot(range(0,20000,100),ls,label=str(a))
    print("alpha: ",a,", final: ",fin)
    if fin<best_l:
        best_l=fin
        best_a=a
plt.legend()
plt.savefig("sgd_step_sizes.png")
plt.close()
print("\n best sgd alpha: ",best_a)

print("\n variable sgd")
def var_sgd(X,y,iters):
    th=np.zeros(X.shape[1])
    n=X.shape[0]
    for t in range(iters):
        a=0.01/(1+t/5000) # 0.01/(1 + 0/5000)
        i=np.random.randint(n)
        th = th - a*(2*X[i]*(X[i]@th-y[i]))
    return th

th=var_sgd(Xtr,ytr,20000)
print("\nfinal loss",loss(Xtr,ytr,th))


print("\n\nproblem 2")
d2=200
n2=200
m=2000

print("\nno reg")
tr_ls=[]
te_ls=[]
for _ in range(10):
    Xtr,ytr,Xte,yte,_ = make_data(d2,n2,m)
    th=solve_ls(Xtr,ytr)
    tr_ls.append(norm_loss(Xtr,ytr,th))
    te_ls.append(norm_loss(Xte,yte,th))
print("train: ",np.mean(tr_ls),", test: ",np.mean(te_ls))

print("ridge")
lams=[.0005,.005,.05,.5,5,50,500]
tr={}
te={}
for l in lams:
    tr[l]=[]
    te[l]=[]

for _ in range(10): # 10
    Xtr,ytr,Xte,yte,th_star = make_data(d2,n2,m)
    for l in lams:
        th=ridge(Xtr,ytr,l)
        tr[l].append(norm_loss(Xtr,ytr,th))
        te[l].append(norm_loss(Xte,yte,th))
        """print("theta: " + str(th[0:5]))
        print("theta_star: " + str(th_star[0:5]))
        print("dif: " + str(th[0:5] - th_star[0:5]))"""

plt.figure()
plt.plot(lams,[np.mean(tr[l]) for l in lams],label="train")
plt.plot(lams,[np.mean(te[l]) for l in lams],label="test")
plt.xscale("log")
plt.legend()
plt.savefig("ridge_errors.png")
plt.close()

for l in lams:
    print(l,np.mean(tr[l]),np.mean(te[l]))

# TODO: average over 10 trials
print("\nsgd")
steps=[0.00005,0.0005,0.005]
test_losses = {step:[] for step in steps}
training_losses = {step:[] for step in steps}
for _ in range(3):
    Xtr,ytr,Xte,yte,th_star = make_data(d2,n2)
    for a in steps:
        th,ls = sgd(Xtr,ytr,a,1000000)
        fin = norm_loss(Xte,yte,th)
        test_losses[a].append(fin)
        training_losses[a].append(norm_loss(Xtr, ytr, th))

for a in steps:
    print("SGD training loss for step = " + str(a) + ": " + str(np.mean(training_losses[a])))
    print("SGD test loss for step = " + str(a) + ": " + str(np.mean(test_losses[a])))


print("\nsgd high d")
alphas=[5e-5,5e-4]
for a in alphas:
    Xtr,ytr,Xte,yte,_ = make_data(d2,n2,m)
    th=np.zeros(d2)
    n=Xtr.shape[0]
    tr_e=[]
    te_e=[]
    ns=[]
    its=[]
    for t in range(1000000):
        if t%5000==0:
            tr_e.append(norm_loss(Xtr,ytr,th))
            te_e.append(norm_loss(Xte,yte,th))
            ns.append(np.linalg.norm(th))
            its.append(t)
        i=np.random.randint(n)
        th=th-a*(2*Xtr[i]*(Xtr[i]@th-ytr[i]))

    fig,ax=plt.subplots(1,3,figsize=(12,4))
    ax[0].plot(its,tr_e)
    ax[1].plot(its,te_e)
    ax[2].plot(its,ns)
    plt.savefig(f"sgd_analysis_alpha_{a}.png")
    plt.close()


print("\n\nproblem 3")
errs=[]
for _ in range(10):
    Xtr,ytr,Xte,yte,_ = make_data(300,200,2000)
    th=ridge(Xtr,ytr,.5)
    n=Xtr.shape[0]
    for t in range(500000):
        a=0.0001/(1+t/10000)
        i=np.random.randint(n)
        th=th-a*(2*Xtr[i]*(Xtr[i]@th-ytr[i]))
    errs.append(norm_loss(Xte,yte,th))

print("\navg test err: ",np.mean(errs))
print("std: ",np.std(errs))
print("\ndone")