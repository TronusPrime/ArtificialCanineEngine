#include <memory>
#include "rclcpp/rclcpp.hpp"
#include <chrono>
#include <algorithm>
#include <cmath>
#include "geometry_msgs/msg/transform_stamped.hpp"
#include "tf2/LinearMath/Quaternion.h"
#include "tf2_ros/transform_broadcaster.h"
#include "rclcpp_action/rclcpp_action.hpp"
#include "ace_msgs/action/look_at.hpp"

using LookAt = ace_msgs::action::LookAt;
using GoalHandle = rclcpp_action::ServerGoalHandle<LookAt>;

class EyeSim: public rclcpp::Node {
public:
    EyeSim() : Node("eye_sim") {
        max_speed_dps_ = declare_parameter("max_speed_dps", 300.0);
        pan_limit_rad_ = declare_parameter("pan_limit_rad", 0.7);
        tilt_limit_rad_ = declare_parameter("tilt_limit_rad", 0.5);
        rate_hz_ = declare_parameter("rate_hz", 100);
        tolerance_rad_ = declare_parameter("tolerance_rad", 0.002);
        broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);
        timer_ = create_wall_timer(std::chrono::duration<double>(1.0 / rate_hz_), [this] { on_timer(); });
        server_ = rclcpp_action::create_server<LookAt>(
            this, "/look_at",
            [this](const rclcpp_action::GoalUUID &, std::shared_ptr<const LookAt::Goal> goal) { return on_goal(goal); },
            [this](std::shared_ptr<GoalHandle> handle) { return on_cancel(handle); },
            [this](std::shared_ptr<GoalHandle> handle) { return on_accepted(handle); }

        );
    }

    void on_timer() {
        if (active_ && active_->is_canceling()) {
            auto result = std::make_shared<LookAt::Result>();
            result->bearing_rad = pan_;
            result->elevation_rad = tilt_;
            result->reached = false;
            active_->canceled(result);
            active_ = nullptr;
            goal_pan_ = pan_;
            goal_tilt_ = tilt_;
        }
        double step = max_speed_dps_ * M_PI / 180.0 / rate_hz_;
        double diff_pan = goal_pan_ - pan_;
        double diff_tilt = goal_tilt_ - tilt_;
        pan_ += std::clamp(diff_pan, -step, step);
        tilt_ += std::clamp(diff_tilt, -step, step);

        if (active_) {
            auto feedback = std::make_shared<LookAt::Feedback>();
            feedback->bearing_rad = pan_;
            feedback->elevation_rad = tilt_;
            active_->publish_feedback(feedback);
        }

        bool pan_done = std::abs(goal_pan_ - pan_) <= tolerance_rad_;
        bool tilt_done = std::abs(goal_tilt_ - tilt_) <= tolerance_rad_;

        if (active_ && pan_done && tilt_done) {
            auto result = std::make_shared<LookAt::Result>();
            result->bearing_rad = pan_;
            result->elevation_rad = tilt_;
            result->reached = true;
            active_->succeed(result);
            active_ = nullptr;
        }

        geometry_msgs::msg::TransformStamped t;
        t.header.stamp = now();
        t.header.frame_id = "head";
        t.child_frame_id = "eye_gaze";
        
        tf2::Quaternion q;
        q.setRPY(0.0, -tilt_, pan_);
        t.transform.rotation.x = q.x();
        t.transform.rotation.y = q.y();
        t.transform.rotation.z = q.z();
        t.transform.rotation.w = q.w();
        
        broadcaster_->sendTransform(t);

    }

    rclcpp_action::GoalResponse on_goal(std::shared_ptr<const LookAt::Goal> goal) {
        double pan = goal->bearing_rad;
        double tilt = goal->elevation_rad;

        if (!std::isfinite(pan) || !std::isfinite(tilt) || std::abs(pan) > pan_limit_rad_ || std::abs(tilt) > tilt_limit_rad_) {
            return rclcpp_action::GoalResponse::REJECT;
        }
        return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
    }

    rclcpp_action::CancelResponse on_cancel(std::shared_ptr<GoalHandle>) {
        return rclcpp_action::CancelResponse::ACCEPT;
    }

    void on_accepted(std::shared_ptr<GoalHandle> handle) {

        if (active_) {
            auto result = std::make_shared<LookAt::Result>();
            result->bearing_rad = pan_;
            result->elevation_rad = tilt_;
            result->reached = false;
            active_->abort(result);
        }
        active_ = handle;
        goal_pan_ = handle->get_goal()->bearing_rad;
        goal_tilt_ = handle->get_goal()->elevation_rad;
    }

    private:
        double pan_ = 0.0;
        double tilt_ = 0.0;
        double pan_limit_rad_;
        double tilt_limit_rad_;
        int rate_hz_;
        double tolerance_rad_;
        double max_speed_dps_;
        double goal_pan_ = 0.0;
        double goal_tilt_ = 0.0;
        rclcpp::TimerBase::SharedPtr timer_;
        std::unique_ptr<tf2_ros::TransformBroadcaster> broadcaster_;
        std::shared_ptr<GoalHandle> active_;
        rclcpp_action::Server<LookAt>::SharedPtr server_;

};

int main(int argc, char ** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<EyeSim>());
    rclcpp::shutdown();
    return 0;
}