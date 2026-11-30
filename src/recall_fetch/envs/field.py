import math

TURN_SPEED = 100.0  # degrees per second
MOVE_SPEED = 5.0    # units per second
DT = 0.1            # seconds per step (our choice)

# The field runs from -FIELD_RADIUS to FIELD_RADIUS on both axes
FIELD_RADIUS = 15.0

# Action numbers, so the code says what it means
TURN_LEFT = 0
TURN_RIGHT = 1
MOVE_FORWARD = 2


class Field:
    def __init__(self, x, y, heading):
        self.x = x
        self.y = y
        self.heading = heading  # degrees; 0 faces +x, 90 faces +y

    def movement(self, action):
        if action == TURN_LEFT:
            self.heading = self.heading + TURN_SPEED * DT
        elif action == TURN_RIGHT:
            self.heading = self.heading - TURN_SPEED * DT
        elif action == MOVE_FORWARD:
            angle = math.radians(self.heading)
            self.x = self.x + MOVE_SPEED * DT * math.cos(angle)
            self.y = self.y + MOVE_SPEED * DT * math.sin(angle)
        else:
            raise ValueError(f"unknown action: {action}")

        # Keep the heading between 0 and 360
        self.heading = self.heading % 360

    def is_outside(self):
        return abs(self.x) > FIELD_RADIUS or abs(self.y) > FIELD_RADIUS
