from scripts.garch import run_garch
from scripts.original_timegan import run_original_timegan
from scripts.timegan_plus import run_timegan_plus

def main():
    run_garch('student_t')
    run_original_timegan('normal', 128)
    run_timegan_plus('student_t')

if __name__ == '__main__':
    main()