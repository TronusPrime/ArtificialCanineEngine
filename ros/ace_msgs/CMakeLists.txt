cmake_minimum_required(VERSION 3.20)

project(ace_msgs VERSION 0.1.0)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/Feeling.msg"
  "msg/Percept.msg"
  "msg/Percepts.msg"
  "msg/Thought.msg"
  "msg/Want.msg"
  "srv/GetStatus.srv"
  "action/LookAt.action"
  DEPENDENCIES std_msgs
)

ament_package()