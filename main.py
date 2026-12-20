

import numpy as np

from project1 import dot, norm, matvec, matmat


def main():

    while True:
        print("\n========== PROJECT 1 ==========")
        print("1. Dot product")
        print("2. Euclidean norm")
        print("3. Matrix-vector multiplication")
        print("4. Matrix-matrix multiplication")
        print("0. Exit")
        print("===============================")

        choice = input("Select an exercise: ")

        # Exercise 1: Dot product
        if choice == "1":
            u = np.array([1, 2, 2])
            v = np.array([3, 0, 4])

            print("\nDot product:", dot(u, v))

        # Exercise 2: Euclidean norm
        elif choice == "2":
            u = np.array([1, 2, 2])

            print("\nEuclidean norm:", norm(u))

        # Exercise 3: Matrix-vector multiplication
        elif choice == "3":
            A = np.array([
                [1, 2],
                [3, 4]
            ])

            x = np.array([5, 6])

            print("\nMatrix-vector multiplication:")
            print(matvec(A, x))

        # Exercise 4: Matrix-matrix multiplication
        elif choice == "4":
            W = np.array([
                [1, -1, 2],
                [0,  3, 1]
            ])

            X = np.array([
                [ 2, 0, 1],
                [ 1, 1, 0],
                [-1, 2, 1]
            ])

            print("\nMatrix-matrix multiplication:")
            print(matmat(W, X))

        elif choice == "0":
            print("Exiting...")
            break

        else:
            print("Invalid choice. Try again.")


if __name__ == "__main__":
    main()
