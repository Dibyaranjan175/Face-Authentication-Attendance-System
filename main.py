import sys

from db import init_db
from face_auth import FaceAuthenticator


def main():
    init_db()
    auth = FaceAuthenticator()

    while True:
        print("\nFace Authentication Attendance System")
        print("1. Register new user")
        print("2. Start attendance (punch-in / punch-out)")
        print("3. Exit")

        choice = input("Select an option: ").strip()

        if choice == "1":
            name = input("Enter user name: ").strip()
            if not name:
                print("Name cannot be empty.")
                continue
            auth.register_user(name)
        elif choice == "2":
            auth.start_attendance_loop()
        elif choice == "3":
            print("Exiting.")
            break
        else:
            print("Invalid choice. Please try again.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        sys.exit(0)