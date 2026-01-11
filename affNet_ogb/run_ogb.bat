rem python predict_link.py --dataset=ogbl-collab --emb_features=80 --n_heads=4 --max_nodes=20000 --init_lr=0.001 --epochs=1000
python predict_link.py --dataset=ogbl-ppa --emb_features=58 --n_heads=4 --max_nodes=20000 --init_lr=0.001 --epochs=500
python predict_link.py --dataset=ogbl-citation2 --emb_features=128 --n_heads=4 --max_nodes=20000 --init_lr=0.0001 --epochs=1000
