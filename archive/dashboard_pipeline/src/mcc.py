"""ISO 18245 merchant category codes -> readable names and broad groups."""

MCC_NAMES = {
    1711: "HVAC & Plumbing Contractors", 3000: "Airlines (United)", 3001: "Airlines (American)",
    3005: "Airlines (British Airways)", 3006: "Airlines (JAL)", 3007: "Airlines (Air France)",
    3008: "Airlines (Lufthansa)", 3009: "Airlines (Air Canada)", 3058: "Airlines (Delta)",
    3066: "Airlines (Southwest)", 3075: "Airlines (Singapore)", 3132: "Airlines (Frontier)",
    3144: "Airlines (Virgin Atlantic)", 3174: "Airlines (JetBlue)", 3256: "Airlines (Alaska)",
    3260: "Airlines (Spirit)", 3359: "Car Rental (Payless)", 3387: "Car Rental (Alamo)",
    3389: "Car Rental (Avis)", 3390: "Car Rental (Dollar)", 3393: "Car Rental (National)",
    3395: "Car Rental (Thrifty)", 3405: "Car Rental (Enterprise)", 3504: "Hotels (Hilton)",
    3509: "Hotels (Marriott)", 3596: "Hotels (Wyndham)", 3640: "Hotels (Hyatt)",
    3684: "Hotels (Budget Host)", 3730: "Hotels (MGM Grand)", 3771: "Hotels (Caesars)",
    3775: "Hotels (Venetian)", 3780: "Hotels (Hilton Hawaiian)",
    4111: "Commuter Transport", 4112: "Passenger Railways", 4121: "Taxis & Rideshare",
    4131: "Bus Lines", 4214: "Freight & Trucking", 4411: "Cruise Lines", 4511: "Airlines & Air Carriers",
    4722: "Travel Agencies", 4784: "Tolls & Bridge Fees", 4814: "Telecom Services",
    4829: "Money Transfer", 4899: "Cable & Streaming", 4900: "Utilities",
    5045: "Computers & Software", 5094: "Precious Stones & Jewelry (Wholesale)",
    5192: "Books & Newspapers (Wholesale)", 5193: "Florist Supplies", 5211: "Lumber & Building Materials",
    5251: "Hardware Stores", 5261: "Lawn & Garden Supply", 5300: "Wholesale Clubs",
    5310: "Discount Stores", 5311: "Department Stores", 5411: "Grocery Stores & Supermarkets",
    5499: "Misc. Food Stores", 5533: "Auto Parts & Accessories", 5541: "Service Stations",
    5621: "Women's Ready-to-Wear", 5651: "Family Clothing", 5655: "Sports Apparel",
    5661: "Shoe Stores", 5712: "Furniture Stores", 5719: "Home Furnishing Stores",
    5722: "Household Appliances", 5732: "Electronics Stores", 5733: "Music Stores",
    5812: "Restaurants", 5813: "Bars & Taverns", 5814: "Fast Food",
    5815: "Digital Media (Books/Movies/Music)", 5816: "Digital Games", 5912: "Drug Stores & Pharmacies",
    5921: "Liquor Stores", 5932: "Antique Shops", 5941: "Sporting Goods", 5942: "Book Stores",
    5947: "Gift & Souvenir Shops", 5970: "Artist & Craft Supply", 5977: "Cosmetic Stores",
    6300: "Insurance", 7011: "Hotels & Lodging", 7210: "Laundry Services",
    7230: "Beauty & Barber Shops", 7276: "Tax Preparation", 7349: "Cleaning & Maintenance",
    7393: "Detective & Security Services", 7531: "Auto Body Repair", 7538: "Auto Service Shops",
    7542: "Car Washes", 7549: "Towing Services", 7801: "Government Lotteries / Gambling",
    7802: "Horse & Dog Racing", 7832: "Movie Theaters", 7922: "Theatrical Producers & Tickets",
    7995: "Betting & Casino Gambling", 7996: "Amusement Parks", 8011: "Doctors & Physicians",
    8021: "Dentists", 8041: "Chiropractors", 8043: "Opticians", 8049: "Podiatrists",
    8062: "Hospitals", 8099: "Medical Services", 8111: "Legal Services",
    8931: "Accounting Services", 9402: "Postal Services",
}

# Broad groups for filtering / colouring (8 groups max – categorical palette cap).
_GROUP_RANGES = [
    ((3000, 3299), "Travel & Transport"), ((3300, 3499), "Travel & Transport"),
    ((3500, 3999), "Travel & Transport"), ((4000, 4799), "Travel & Transport"),
    ((4800, 4999), "Bills, Telecom & Transfers"),
    ((5000, 5399), "Retail & Wholesale"), ((5400, 5499), "Groceries & Food Stores"),
    ((5500, 5599), "Automotive"), ((5600, 5799), "Retail & Wholesale"),
    ((5800, 5814), "Dining"), ((5815, 5816), "Entertainment & Digital"),
    ((5817, 5999), "Retail & Wholesale"), ((6000, 6999), "Bills, Telecom & Transfers"),
    ((7000, 7299), "Travel & Transport"), ((7300, 7499), "Services"),
    ((7500, 7599), "Automotive"), ((7800, 7999), "Entertainment & Digital"),
    ((8000, 8999), "Services"), ((9000, 9999), "Services"), ((1000, 2999), "Services"),
]
_OVERRIDES = {7011: "Travel & Transport", 7210: "Services", 7230: "Services", 7276: "Services"}

MCC_GROUPS = [
    "Groceries & Food Stores", "Retail & Wholesale", "Dining", "Automotive",
    "Travel & Transport", "Bills, Telecom & Transfers", "Entertainment & Digital", "Services",
]


def mcc_name(code: int) -> str:
    return MCC_NAMES.get(int(code), f"MCC {int(code)}")


def mcc_group(code: int) -> str:
    code = int(code)
    if code in _OVERRIDES:
        return _OVERRIDES[code]
    for (lo, hi), g in _GROUP_RANGES:
        if lo <= code <= hi:
            return g
    return "Services"
