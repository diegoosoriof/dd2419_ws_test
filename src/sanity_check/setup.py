from setuptools import find_packages, setup

package_name = 'sanity_check'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='sneezy',
    maintainer_email='afbj@kth.se',
    description='TODO: Package description',
    license='MIT',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'teleop_velocity_cmd = sanity_check.teleop_velocity_cmd:main',
            'wheel_controller = sanity_check.wheel_controller:main',
        ],
    },
)
