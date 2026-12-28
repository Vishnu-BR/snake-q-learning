import turtle
import time
import random

# Window Setup
wn = turtle.Screen()
wn.title("Snake AI Target")
wn.bgcolor("black")
wn.setup(width=400, height=400)
wn.tracer(0)

# Game Elements
head = turtle.Turtle()
head.speed(0)
head.shape("square")
head.color("green")
head.penup()
head.goto(0,0)
head.direction = "stop"

food = turtle.Turtle()
food.speed(0)
food.shape("circle")
food.color("red")
food.penup()
food.goto(0,100)

segments = []

# Manual Controls
def go_up():
    if head.direction != "down": head.direction = "up"
def go_down():
    if head.direction != "up": head.direction = "down"
def go_left():
    if head.direction != "right": head.direction = "left"
def go_right():
    if head.direction != "left": head.direction = "right"

wn.listen()
wn.onkeypress(go_up, "Up")
wn.onkeypress(go_down, "Down")
wn.onkeypress(go_left, "Left")
wn.onkeypress(go_right, "Right")

def move():
    if head.direction == "up": head.sety(head.ycor() + 20)
    if head.direction == "down": head.sety(head.ycor() - 20)
    if head.direction == "left": head.setx(head.xcor() - 20)
    if head.direction == "right": head.setx(head.xcor() + 20)

while True:
    wn.update()
    
    # Boundary / Self Collision resets game
    if head.xcor()>190 or head.xcor()<-190 or head.ycor()>190 or head.ycor()<-190:
        time.sleep(0.5)
        head.goto(0,0)
        head.direction = "stop"
        for s in segments: s.goto(1000, 1000)
        segments.clear()

    # Food collision
    if head.distance(food) < 20:
        food.goto(random.randint(-9, 9) * 20, random.randint(-9, 9) * 20)
        new_segment = turtle.Turtle()
        new_segment.speed(0)
        new_segment.shape("square")
        new_segment.color("darkgreen")
        new_segment.penup()
        segments.append(new_segment)

    # Move body segments
    for index in range(len(segments)-1, 0, -1):
        segments[index].goto(segments[index-1].xcor(), segments[index-1].ycor())
    if len(segments) > 0:
        segments[0].goto(head.xcor(), head.ycor())

    move()
    
    for s in segments:
        if s.distance(head) < 20:
            time.sleep(0.5)
            head.goto(0,0)
            head.direction = "stop"
            for seg in segments: seg.goto(1000, 1000)
            segments.clear()
            
    time.sleep(0.1)
