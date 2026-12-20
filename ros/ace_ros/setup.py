from setuptools import find_packages, setup

package_name = 'ace_ros'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/ace.launch.py']),
        ('share/' + package_name + '/rviz', ['rviz/ace.rviz']),
        ('share/' + package_name + '/config', ['config/ace.yaml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Sami Hasan',
    maintainer_email='112351341+TronusPrime@users.noreply.github.com',
    description='TODO: Package description',
    license='Proprietary',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'vision = ace_ros.vision_node:main',
            'brain = ace_ros.brain_node:main',
            'replay = ace_ros.replay:main',
        ],
    },
)
