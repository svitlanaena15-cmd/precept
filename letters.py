# матриці 

letters = {
    'S': [
        "01110",
        "10000",
        "01110",
        "00001",
        "11110"
    ],
    'V': [
        "10001",
        "10001",
        "10001",
        "01010",
        "00100"
    ],
    'Y': [
        "10001",
        "10001",
        "01010",
        "00100",
        "00100"
    ],
    'E': [
        "11111",
        "10000",
        "11110",
        "10000",
        "11111"
    ]
}

def get_input_vector(letter):
    matrix = letters[letter]
    flat = []
    for row in matrix:
        for ch in row:
            flat.append(int(ch))
    return flat