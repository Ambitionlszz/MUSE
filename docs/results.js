// Aggregate snapshots of the linked CSVs, including for offline presentations.
const scores = {
  "rows": [
    {
      "id": "din",
      "values": [
        0.6079987940368227,
        0.6351889868315461,
        0.3855924201489573
      ]
    },
    {
      "id": "dien",
      "values": [
        0.591773868988698,
        0.6198187298546738,
        0.3891010623174156
      ]
    },
    {
      "id": "sim-hard",
      "values": [
        0.6137784787528723,
        0.6406048075236742,
        0.3845039354716391
      ]
    },
    {
      "id": "sim-soft",
      "values": [
        0.6130075265094782,
        0.6422528990069163,
        0.38420385318093414
      ]
    },
    {
      "id": "muse",
      "values": [
        0.614863666381356,
        0.6442073898941106,
        0.3837825796040616
      ]
    }
  ],
  "detail": [
    {
      "id": "ta_only",
      "values": [
        0.607959417621367,
        0.6389741694612471,
        0.38486663309565505
      ]
    },
    {
      "id": "simtier_only",
      "values": [
        0.6150395726400422,
        0.6439351036210157,
        0.38382350825291306
      ]
    },
    {
      "id": "ta_simtier",
      "values": [
        0.6148539518755698,
        0.6444610139893764,
        0.383725758714215
      ]
    },
    {
      "id": "sa_ta_only",
      "values": [
        0.6105566687886806,
        0.6402047820419463,
        0.3846302090290929
      ]
    },
    {
      "id": "sa_ta_simtier",
      "values": [
        0.614863666381356,
        0.6442073898941106,
        0.3837825796040616
      ]
    }
  ],
  "names": {
    "din": "DIN",
    "dien": "DIEN",
    "sim-hard": "SIM-Hard",
    "sim-soft": "SIM-Soft",
    "muse": "MUSE",
    "ta_only": "TA",
    "simtier_only": "SimTier",
    "ta_simtier": "TA + SimTier",
    "sa_ta_only": "SA-TA",
    "sa_ta_simtier": "SA-TA + SimTier (MUSE)"
  },
  "metrics": [
    "GAUC",
    "AUC",
    "LogLoss"
  ]
};
