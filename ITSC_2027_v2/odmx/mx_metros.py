"""Official metropolitan zones (SEDATU-CONAPO-INEGI, "Metropolis de Mexico 2020"), municipality names
by state code.  Names are matched to INEGI codes with the national catalogue (accents/case ignored)."""

CDMX = ["Azcapotzalco", "Coyoacán", "Cuajimalpa de Morelos", "Gustavo A. Madero", "Iztacalco", "Iztapalapa",
        "La Magdalena Contreras", "Milpa Alta", "Álvaro Obregón", "Tláhuac", "Tlalpan", "Xochimilco",
        "Benito Juárez", "Cuauhtémoc", "Miguel Hidalgo", "Venustiano Carranza"]
EDOMEX_ZMVM = ["Acolman", "Amecameca", "Apaxco", "Atenco", "Atizapán de Zaragoza", "Atlautla", "Axapusco",
               "Ayapango", "Coacalco de Berriozábal", "Cocotitlán", "Coyotepec", "Cuautitlán", "Chalco",
               "Chiautla", "Chicoloapan", "Chiconcuac", "Chimalhuacán", "Ecatepec de Morelos", "Ecatzingo",
               "Huehuetoca", "Hueypoxtla", "Huixquilucan", "Isidro Fabela", "Ixtapaluca", "Jaltenco",
               "Jilotzingo", "Juchitepec", "Melchor Ocampo", "Naucalpan de Juárez", "Nezahualcóyotl",
               "Nextlalpan", "Nicolás Romero", "Nopaltepec", "Otumba", "Ozumba", "Papalotla", "La Paz",
               "San Martín de las Pirámides", "Tecámac", "Temamatla", "Temascalapa", "Tenango del Aire",
               "Teoloyucan", "Teotihuacán", "Tepetlaoxtoc", "Tepetlixpa", "Tepotzotlán", "Tequixquiac",
               "Texcoco", "Tezoyuca", "Tlalmanalco", "Tlalnepantla de Baz", "Tultepec", "Tultitlán",
               "Villa del Carbón", "Zumpango", "Cuautitlán Izcalli", "Valle de Chalco Solidaridad", "Tonanitla"]

METROS = {
    "Valle de Mexico": {"09": CDMX, "15": EDOMEX_ZMVM, "13": ["Tizayuca"]},
    "Guadalajara": {"14": ["Guadalajara", "Zapopan", "San Pedro Tlaquepaque", "Tonalá", "Tlajomulco de Zúñiga",
                           "El Salto", "Juanacatlán", "Ixtlahuacán de los Membrillos", "Zapotlanejo",
                           "Acatlán de Juárez"]},
    "Monterrey": {"19": ["Abasolo", "Apodaca", "Cadereyta Jiménez", "El Carmen", "Ciénega de Flores", "García",
                         "San Pedro Garza García", "General Escobedo", "General Zuazua", "Guadalupe", "Juárez",
                         "Monterrey", "Pesquería", "Salinas Victoria", "San Nicolás de los Garza", "Hidalgo",
                         "Santa Catarina", "Santiago"]},
    "Puebla": {"21": ["Acajete", "Amozoc", "Coronango", "Cuautlancingo", "Chiautzingo", "Domingo Arenas",
                      "Huejotzingo", "Juan C. Bonilla", "Ocoyucan", "Puebla", "San Andrés Cholula",
                      "San Felipe Teotlalcingo", "San Gregorio Atzompa", "San Martín Texmelucan",
                      "San Miguel Xoxtla", "San Pedro Cholula", "San Salvador el Verde", "Tepatlaxco de Hidalgo",
                      "Tlaltenango"],
               "29": ["Ixtacuixtla de Mariano Matamoros", "Mazatecochco de José María Morelos",
                      "Tepetitla de Lardizábal", "Acuamanala de Miguel Hidalgo", "Nativitas", "San Pablo del Monte",
                      "Tenancingo", "Teolocholco", "Tepeyanco", "Tetlatlahuca", "Papalotla de Xicohténcatl",
                      "Xicohtzinco", "Zacatelco", "San Jerónimo Zacualpan", "San Juan Huactzinco",
                      "San Lorenzo Axocomanitla", "Santa Ana Nopalucan", "Santa Apolonia Teacalco",
                      "Santa Catarina Ayometla", "Santa Cruz Quilehtla"]},
    "Toluca": {"15": ["Almoloya de Juárez", "Calimaya", "Chapultepec", "Lerma", "Metepec", "Mexicaltzingo",
                      "Ocoyoacac", "Otzolotepec", "Rayón", "San Antonio la Isla", "San Mateo Atenco", "Temoaya",
                      "Tenango del Valle", "Toluca", "Xonacatlán", "Zinacantepec"]},
}
