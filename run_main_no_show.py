import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.show = lambda *args, **kwargs: None
import runpy
import time
print('starting run_main_no_show')
start = time.time()
runpy.run_path('main.py', run_name='__main__')
print('completed in', time.time() - start)
