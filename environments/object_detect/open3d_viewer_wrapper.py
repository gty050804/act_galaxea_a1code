
import open3d as o3d


class Viewer:
    def __init__(self):
        viser = o3d.visualization.Visualizer()
        viser.create_window("out")
        viser.get_render_option().point_size = 4
        self.viser = viser
        self.params = None
    def render(self,geoms):
        self.viser.clear_geometries()
        if not isinstance(geoms,list):
            geoms = [geoms]
        
        for geom in geoms:
            self.viser.add_geometry(geom)
        
        if self.params is None:
            self.viser.run()
            ctrl = self.viser.get_view_control()
            self.params = ctrl.convert_to_pinhole_camera_parameters()

        else:
            ctrl: o3d.visualization.ViewControl = self.viser.get_view_control()
            ctrl.convert_from_pinhole_camera_parameters(self.params)

            self.viser.poll_events()

            self.params = ctrl.convert_to_pinhole_camera_parameters()


if __name__ == '__main__':
    import h5py
    color = [[0,1,0],[1,0,0]]
    with h5py.File("data_tmp/grasp_can_1107_3d/episode_38.hdf5",'r') as f:
        pcs = f["pts_3d"][()]
        viewer = Viewer()
        for pc in pcs:

            pcds = []
            for i, opc in enumerate(pc):
                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(opc)
                pcd.paint_uniform_color(color[i])
                pcds.append(pcd)
            viewer.render(pcds)