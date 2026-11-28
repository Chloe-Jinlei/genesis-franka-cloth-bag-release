"""Append a contact-only free-strap regrasp/lift to the recorded teddy release.

The native world waits between file commands without advancing time. All robot
motion uses continuous PD targets. Cloth vertices are observed, never pinned or
assigned. No teddy containment prerequisite is used for this requested action.
"""
from pathlib import Path
import argparse
import shutil
import time

from final_stage_live import LiveStage, write_json, np, Rotation, cKDTree
from motion import command_pd, hold_trajectory
from contact_grasp import cloth_grasp_frame


class StrapLiftStage(LiveStage):
    def __init__(self, args):
        super().__init__(args)
        source_status = self.payload['source_status']
        if not source_status.get('released') or not source_status.get('release_action_completed'):
            raise ValueError('Start from the recorded completed teddy release')
        self.released = True
        self.release_completed_time = 0.
        self.release_tcp = self.current()['tcp_right'].copy()
        self.right_strap_held = False
        self.grasp_reference = None
        self.current_row = int(args.strap_row)
        if not 3 <= self.current_row <= 33:
            raise ValueError('Choose an interior row of the free strap')
        asset = Path(__file__).resolve().parents[1] / 'assets' / self.config['bag']['npz_file']
        with np.load(asset, allow_pickle=False) as z:
            grid = z['handle_back_grid'].copy()
            query = z['points'][grid] + self.config['bag']['position']
        error, indices = cKDTree(self.rest['bag']).query(query.reshape(-1, 3))
        if error.max() > 1e-6:
            raise ValueError('Free-strap material mapping mismatch')
        self.free_grid = indices.reshape(grid.shape)
        self.right_strap_ids = self.free_grid[self.current_row].copy()
        self.cloth_finger_limit = 4.
        self.report.update(
            scope='Native checkpoint recovery after recorded direct release; append free-strap grasp and lift',
            requested_action='right_arm_regrasp_hanging_back_strap_and_lift',
            source_release_completed=True, source_release_status=source_status['status'],
            release_action_completed=True, containment_used_to_authorize_new_action=False,
            free_strap='handle_back', free_strap_row=self.current_row,
            free_strap_material_indices=self.right_strap_ids.tolist(),
            prior_scene_and_material_parameters_unchanged=True,
            maximum_joint_velocity_rad_s=.65, maximum_joint_acceleration_rad_s2=1.2,
            strap_lift_completed=False)
        source = self.out / 'source'
        source.mkdir(exist_ok=True)
        for name in ('strap_lift_live.py', 'final_stage_live.py', 'native_checkpoint_restart.py'):
            path = Path(__file__).resolve().parent / name
            shutil.copy2(path, source / name)
        self.initial_left_command = self.qcmd['left'].copy()
        self.strap_trace = []
        self.save('ready')

    def strap_observation(self, preferred_approach=None, preferred_closing=None):
        row = self.current()
        _, hand_rotation = self.planner.fk('right', row['q_right'][:7])
        frame = cloth_grasp_frame(row['bag'], self.rest['bag_faces'], self.right_strap_ids,
            preferred_approach=hand_rotation.apply([0, 0, 1]) if preferred_approach is None else preferred_approach,
            preferred_closing=hand_rotation.apply([0, 1, 0]) if preferred_closing is None else preferred_closing,
            shell_radius=self.config['bag']['thickness'])
        return frame, row

    def observe(self):
        error = super().observe()
        if hasattr(self, 'right_strap_ids'):
            row = self.current()
            distance = float(np.linalg.norm(row['bag'][self.right_strap_ids] - row['tcp_right'], axis=1).min())
            reaction = self.reactions[-1]['right_finger_opening_projection_n']
            self.strap_trace.append({'time_s': self.time,
                'material_center_m': row['bag'][self.right_strap_ids].mean(0).tolist(),
                'tcp_right_m': row['tcp_right'].tolist(), 'nearest_material_distance_m': distance,
                'opening_reaction_n': reaction, 'grasp_required': self.right_strap_held})
            if self.right_strap_held and (distance > .018 or min(reaction) <= .05):
                error = error or 'Right fingers lost the selected free-strap contact'
            if not np.array_equal(self.qcmd['left'], self.initial_left_command):
                error = error or 'Left arm command changed during right-arm-only action'
        return error

    def selected_patch_between_pads(self, state):
        _, rotation = self.planner.fk('right', state['q_right'][:7])
        local = (state['bag'][self.right_strap_ids] - state['tcp_right']) @ rotation.as_matrix()
        # At least one selected material node must occupy the actual pad gap.
        # Force reactions alone cannot distinguish cloth from another object.
        half_gap = float(np.mean(state['q_right'][-2:]))
        inside = ((np.abs(local[:,0]) <= .009) & (np.abs(local[:,2]) <= .009)
                  & (np.abs(local[:,1]) <= half_gap + .001))
        return bool(inside.any()), local

    def execute(self, packet):
        kind, name = packet['type'], packet['name']
        if kind == 'observe_strap':
            frame, state = self.strap_observation(packet.get('preferred_approach'), packet.get('preferred_closing'))
            self.capture(name, True)
            write_json(self.out / (name + '-grasp.json'), {'time_s':self.time, 'frame':frame.as_dict(),
                'free_strap_row':self.current_row, 'material_indices':self.right_strap_ids,
                'actual_tcp_right':state['tcp_right'], 'actual_q_right':state['q_right'],
                'command_right':self.qcmd['right']})
            self.save('ready')
            return
        if kind == 'finish_strap_lift':
            state = self.current()
            rise = None if self.grasp_reference is None else float(
                state['bag'][self.right_strap_ids].mean(0)[2] - self.grasp_reference[2])
            if self.paused or not self.right_strap_held or rise is None or rise < packet.get('minimum_rise_m', .08):
                raise RuntimeError('Selected strap has not completed the requested physical lift')
            self.report.update(strap_lift_completed=True, selected_material_rise_m=rise,
                right_strap_contact_retained=True, left_arm_command_unchanged=True,
                teddy_placement_success_assessed=False)
            write_json(self.out / 'strap_contact_trace.json', self.strap_trace)
            self.capture(name, True)
            self.save('strap_lift_completed')
            self.finished = True
            return
        if kind not in ('move', 'close_strap', 'hold', 'open_strap'):
            raise ValueError('Unsupported strap-lift command')
        qs = {s:q.copy() for s,q in self.qcmd.items()}
        start = dict(self.fingers)
        if kind == 'move':
            rotation = Rotation.from_quat(packet['rotation_xyzw']) if 'rotation_xyzw' in packet else self.planner.fk('right', qs['right'])[1]
            plan = self.planner.trajectory(qs, {'right':packet['right_tcp']}, rotations={'right':rotation},
                duration=packet.get('duration', 2.), finger_start=start, finger_end=start,
                max_joint_velocity=.65, max_joint_acceleration=1.2, clearance_margin=.008, validate_samples=201)
        else:
            end = dict(start)
            if kind == 'close_strap':
                end['right'] = 0.
            elif kind == 'open_strap':
                end['right'] = .04
            plan = hold_trajectory(qs, packet.get('duration', .5), start, end)
            for when in np.linspace(0, plan.duration, 101):
                sample = plan.sample(float(when))
                if min(v['distance'] for v in self.planner.clearance(sample['q'], sample['finger']).values()) < .008:
                    raise RuntimeError('Gripper motion has less than 8 mm rigid clearance')
        if kind == 'close_strap':
            limit = np.array([87,87,87,87,12,12,12,self.cloth_finger_limit,self.cloth_finger_limit], float)
            self.robots['right'].set_dofs_force_range(-limit, limit)
            self.report['right_finger_force_limit_for_cloth_n'] = self.cloth_finger_limit
        if kind == 'open_strap':
            self.right_strap_held = False
        self.events.append({'name':name,'command':packet,'start':self.time,'duration':plan.duration})
        print(f'PHASE {name} duration={plan.duration:.3f}', flush=True)
        error = None
        last_progress = time.monotonic()
        for step in range(1, int(np.ceil(plan.duration / self.dt)) + 1):
            sample = plan.sample(min(step*self.dt, plan.duration))
            command_pd(self.robots, self.dofs, sample)
            self.scene.step()
            self.time += self.dt
            self.qcmd = {s:sample['q'][s].copy() for s in self.robots}
            self.fingers = sample['finger'].copy()
            error = self.observe()
            if step % 10 == 0:
                self.capture(name)
            if (self.out / 'SNAPSHOT').exists():
                self.capture('latest', True)
                write_json(self.out/'latest_physics.json', {'time_s':self.time,'metrics':self.metrics[-1],
                    'reaction':self.reactions[-1], 'strap':self.strap_trace[-1]})
                (self.out / 'SNAPSHOT').unlink()
            if time.monotonic() - last_progress > 15:
                print(f'PROGRESS {name} t={self.time:.3f}', flush=True)
                last_progress = time.monotonic()
            if error or (self.out / 'PAUSE').exists():
                break
        if (self.out / 'PAUSE').exists():
            (self.out / 'PAUSE').unlink()
            error = error or 'Requested pause'
        if not error and kind == 'close_strap':
            state = self.current()
            distance = float(np.linalg.norm(state['bag'][self.right_strap_ids] - state['tcp_right'], axis=1).min())
            reactions = self.reactions[-1]['right_finger_opening_projection_n']
            between, local_patch = self.selected_patch_between_pads(state)
            self.report['strap_closure'] = {'time_s':self.time,'material_distance_m':distance,
                'right_opening_reaction_n':reactions,'actual_finger_q_m':state['q_right'][-2:].tolist(),
                'selected_patch_between_actual_pads':between,'patch_in_hand_frame_m':local_patch.tolist()}
            if distance > .018 or min(reactions) <= .1 or not between:
                error = 'Closure did not establish two-sided contact on the selected strap'
            else:
                self.right_strap_held = True
                self.grasp_reference = state['bag'][self.right_strap_ids].mean(0).copy()
                self.report['strap_grasp_center_before_lift_m'] = self.grasp_reference.tolist()
        self.events[-1].update(end=self.time, error=error)
        self.capture(name, True)
        self.paused = bool(error)
        write_json(self.out / 'strap_contact_trace.json', self.strap_trace)
        self.save('paused_after_error' if error else 'ready', error)
        print('PAUSED '+str(error) if error else 'READY '+name, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', required=True)
    ap.add_argument('--native-checkpoint-source', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--time', type=float, default=46.815)
    ap.add_argument('--torque-limit', type=float, default=.30)
    ap.add_argument('--strap-row', type=int, default=24)
    args = ap.parse_args()
    live = StrapLiftStage(args)
    live.loop()


if __name__ == '__main__':
    main()
