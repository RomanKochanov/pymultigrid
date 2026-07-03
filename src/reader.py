# ==============================================================================
# HITRAN LINE LIST READER
# ==============================================================================

class Reader:
    pass

class HITRANReader(Reader):
    """Reader for fixed-width HITRAN .par line lists."""
    
    header = [ # header for line profile parameters (except ones that are passed explicitly)
        'gamma_air', 
        'gamma_self', 
        'elower', 
        'n_air', 
        'delta_air'
    ]

    @staticmethod
    def _parse_line(line: str) -> Optional[SpectralLine]:
        if len(line) < 67:
            return (None,None,None)
        try:
            molec_id = int(line[0:2].strip())
                
            local_iso_id = int(line[2:3].strip())
            if local_iso_id==0: local_iso_id = 10
                
            nu = float(line[3:15].strip())
            sw = float(line[15:25].strip())
            #a = float(line[25:35].strip())
            gamma_air = float(line[35:40].strip())
            gamma_self = float(line[40:45].strip())
            elower = float(line[45:55].strip())
            n_air = float(line[55:59].strip())
            delta_air = float(line[59:67].strip())
        except ValueError:
            return (None,None,None)

        return molec_id, local_iso_id, nu, sw,
        (
            gamma_air, 
            gamma_self, 
            elower, 
            n_air, 
            delta_air,  
        )

        #return SpectralLine(
        #    mol_id=mol_id,
        #    iso_id=iso_id,
        #    nu=nu,
        #    S=S,
        #    A=A,
        #    gamma_air=gamma_air,
        #    gamma_self=gamma_self,
        #    E_low=E_low,
        #    n_air=n_air,
        #    delta_air=delta_air,
        #    g_upper=0,
        #    g_lower=0,
        #)

    @staticmethod
    def read_par_file(file_path: str,
                      wavenumber_min: float,
                      wavenumber_max: float,
                      intensity_threshold: float = 0.0)
        molec_ids = []
        local_iso_ids = []
        profile_centers = []
        profile_intensities = []
        db_paramss = []
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            for raw in f:
                molec_id, local_iso_id, profile_center, profile_intensity, db_params = HITRANReader._parse_line(raw)
                if molec_id is None:
                    continue
                if profile_center < wavenumber_min or profile_center > wavenumber_max:
                    continue
                if profile_intensity < intensity_threshold:
                    continue
                molec_ids.append(molec_id) 
                local_iso_ids.append(local_iso_id) 
                profile_centers.append(profile_center)  
                profile_intensities.append(profile_intensity) 
                db_paramss.append(db_params)
        molec_ids = np.array(molec_ids)
        local_iso_ids = np.array(local_iso_ids)
        profile_centers = np.array(profile_centers)
        profile_intensities = np.array(profile_intensities)
        db_paramss = np.array(db_paramss)
        return molec_ids, local_iso_ids, profile_centers, profile_intensities, db_paramss
