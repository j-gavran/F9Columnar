import glob
import logging
import os


class ArcBatchSubmitter:
    def __init__(self, jobs_dir, cluster_lst=None):
        """Class for submitting batch jobs to ARC using aCT.

        Parameters
        ----------
        jobs_dir : str
            Directory containing .xrsl files.
        cluster_lst : list, optional
            List of sites to use, by default None. If None will use arc-client/config.yaml.

        Note
        ----
        Need to `export PYTHONPATH=.` if running this script from act_venv.

        aCT usage
        ---------
        usage: act [-h] [--server SERVER] [--port PORT] [--conf CONF] [-v]
           {info,clean,fetch,get,kill,proxy,resub,stat,sub,cat} ...

        positional arguments:
        {info,clean,fetch,get,kill,proxy,resub,stat,sub,cat}
            info                show info about aCT server
            clean               clean failed, done and donefailed jobs
            fetch               fetch failed jobs
            get                 download results of done and donefailed jobs
            kill                kill jobs
            proxy               submit proxy certificate
            resub               resubmit failed jobs
            stat                print status for jobs
            sub                 submit job descriptions
            cat                 print stdout or stderr of the job

        optional arguments:
        -h, --help            show this help message and exit
        --server SERVER       URL of aCT server
        --port PORT           port of aCT server
        --conf CONF           path to configuration file
        -v, --verbose         output debug logs

        References
        ----------
        [1] - https://indico.ijs.si/event/2165/#2-act-hands-on-tutorial

        """
        self.jobs_dir = jobs_dir
        self.cluster_lst = ",".join(cluster_lst) if cluster_lst is not None else None

    def _get_xrsl_files(self):
        return glob.glob(f"{self.jobs_dir}/*.xrsl")

    def submit(self, n_jobs=None):
        jobs = self._get_xrsl_files()

        if len(jobs) == 0:
            logging.error("No jobs found!")
            return None

        if n_jobs is not None:
            jobs = jobs[:n_jobs]

        for i, job in enumerate(jobs):
            print(30 * "=")
            print(f"Job {i}/{len(jobs)}")

            if self.cluster_lst is None:
                os.system(f"act sub {job}")
            else:
                os.system(f"act sub {job} --clusterlist {self.cluster_lst}")

        return self
