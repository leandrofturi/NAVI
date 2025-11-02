import cProfile
import pstats
import io

pr = cProfile.Profile()
pr.enable()

# resultado = main()

pr.disable()
s = io.StringIO()
ps = pstats.Stats(pr, stream=s).strip_dirs().sort_stats("cumulative")
ps.print_stats(40)  # top 40
print(s.getvalue())
