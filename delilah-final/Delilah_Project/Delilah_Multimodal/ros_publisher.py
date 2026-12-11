import sys
import time
import rclpy
from std_msgs.msg import String

# ==================================================
# 1. CONFIGURATION
# ==================================================

TOPIC_NAME = "/target_object"

VALID_OBJECTS = [
    "sunflower",
    "tissues",
    "reeses",
    "dino"
]

# ==================================================
# 2. ROS 2 PUBLISHER
# ==================================================

def main():

    # Receive target object from command-line argument
    if len(sys.argv) != 2:
        print("Usage: python3 ros_publisher.py <object>")
        return 1

    target_object = sys.argv[1].lower()

    # Validate target object
    if target_object not in VALID_OBJECTS:
        print("Invalid target object:", target_object)
        return 1

    # Initialize ROS 2
    rclpy.init(args=[])

    # Create ROS 2 node
    node = rclpy.create_node("delilah_audio")

    # Create publisher
    publisher = node.create_publisher(
        String,
        TOPIC_NAME,
        10
    )

    try:

        # Wait for subscriber discovery
        print("Waiting for subscriber...")

        deadline = time.monotonic() + 5.0

        while publisher.get_subscription_count() == 0:

            if time.monotonic() >= deadline:
                print("No subscriber detected.")
                return 1

            rclpy.spin_once(node, timeout_sec=0.1)

        # Create ROS 2 message
        msg = String()
        msg.data = target_object

        # Publish target object
        publisher.publish(msg)

        # Allow time for message delivery
        time.sleep(0.5)

        print("Published target object:", target_object)

        return 0

    finally:

        node.destroy_node()
        rclpy.shutdown()

# ==================================================
# 3. PROGRAM ENTRY POINT
# ==================================================

if __name__ == "__main__":
    sys.exit(main())